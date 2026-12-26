import inspect

import jax.numpy as jnp
from jax import random
from numpyro import handlers
from numpyro.infer.util import log_density

import lqg.tracking as tracking
from lqg.infer.models import common_lqg_model, get_model_params, lqg_model
from lqg.infer.utils import infer
from lqg.infer.mle import LogBox, max_likelihood, parameter_recovery
from lqg.tracking import BoundedActor, PointMassSubjectiveActor, SubjectiveActor


def test_lqg_infer_shapes():
    """Check that LQG conditional distribution has the correct shapes"""
    model = SubjectiveActor(T=500)

    x = model.simulate(random.PRNGKey(113), n=20)

    assert model.conditional_distribution(x).shape()[1] == (x.shape[1] - 1)


def test_lqg_likelihood():
    """Assert that likelihood does not raise an exception (and does not include nans)."""

    model = BoundedActor(T=500)

    x = model.simulate(random.PRNGKey(123), n=20)

    assert model.log_likelihood(x).all()


def test_lqg_likelihood_with_initial_state():
    """Check that likelihood works with different given initial state."""

    model = BoundedActor(T=500)

    x = model.simulate(random.PRNGKey(123), n=20)

    assert model.log_likelihood(x, x0=jnp.zeros((x.shape[0], 1))).all()


def test_numpyro_distribution():
    """Test that conversion to numpyro model runs."""

    T = 500
    model = BoundedActor(T=T)

    numpyro_model = model.to_numpyro()

    # simply check that it runs through
    assert numpyro_model is not None

    x = numpyro_model.sample(random.PRNGKey(0), sample_shape=(10,))

    assert x.shape == (10, T + 1, 2)

    assert numpyro_model.log_prob(x) is not None

    key = random.PRNGKey(2)
    assert handlers.seed(numpyro_model, rng_seed=0)(rng_key=key).shape == (T + 1, 2)

    mcmc = infer(x, num_samples=10, num_warmup=10, model=BoundedActor)

    assert mcmc.get_samples() is not None


def test_max_likelihood_recovers_parameters():
    """Check that MLE recovers parameters from synthetic observations."""
    true_params = dict(
        action_cost=0.01,
        action_variability=0.25,
        sigma_target=8.0,
        sigma_cursor=2.0,
    )
    model = BoundedActor(T=100, **true_params)
    x = model.simulate(random.PRNGKey(7), n=100)

    params = max_likelihood(
        key=random.PRNGKey(7),
        x=x,
        model=BoundedActor,
        max_steps=300,
        sigma_target=true_params["sigma_target"],
        sigma_cursor=true_params["sigma_cursor"],
    )

    assert jnp.isclose(params["action_cost"], true_params["action_cost"], atol=0.002)
    assert jnp.isclose(
        params["action_variability"], true_params["action_variability"], atol=0.02
    )


def test_parameter_recovery_runs():
    """Check that parameter recovery runs for a model with fixed parameters and custom bounds."""
    results = parameter_recovery(
        random.PRNGKey(0),
        PointMassSubjectiveActor,
        num_datasets=2,
        T=50,
        num_trials=2,
        max_steps=5,
        num_restarts=1,
        progress=False,
        constraints={"action_cost": LogBox(low=1e-10, high=1.0)},
        dt=1 / 60.0,
        tau=0.066,
        force_cost=0.0,
    )

    assert set(results["true"]) == set(results["estimate"])
    assert "tau" not in results["true"] and "force_cost" not in results["true"]
    for values in [*results["true"].values(), *results["estimate"].values()]:
        assert values.shape == (2,)
    assert results["ll_true"].shape == results["ll_estimate"].shape == (2,)


def test_log_density_all_public_models():
    """Check that log_density works for all models exposed in `lqg.tracking`.

    For models with a `dim` argument, both 1D and 2D models are tested. The
    2D cases cover the regression where `dim` was silently dropped in
    `lqg_model`, causing a shape mismatch during likelihood evaluation.
    """
    for name in tracking.__all__:
        model_class = getattr(tracking, name)
        has_dim = "dim" in inspect.signature(model_class.__init__).parameters
        for dim in [1, 2] if has_dim else [None]:
            kwargs = {"T": 50}
            fixed = {}
            if dim is not None:
                kwargs["dim"] = dim
                fixed["dim"] = dim
            model = model_class(**kwargs)
            x = model.simulate(random.PRNGKey(0), n=3)
            # only the observed state dimensions are used for inference
            x = x[..., : model.dynamics.F.shape[0]]

            ll = log_density(
                lqg_model,
                (x,),
                {"model_type": model_class, **fixed},
                get_model_params(model_class),
            )[0]

            assert jnp.isfinite(ll), f"{name} (dim={dim})"


def test_common_lqg_model_likelihood():
    """Check that common_lqg_model gives the same likelihood as BoundedActor
    for the same parameters and trajectories."""
    T = 20
    params = get_model_params(BoundedActor)
    model = BoundedActor(T=T, **params)

    x = jnp.stack(
        [model.simulate(random.PRNGKey(n), n=2) for n in range(2)],
        axis=0,
    )

    # share all parameters except sigma_target, which is condition-specific
    fixed = {
        name: jnp.array(value)
        for name, value in params.items()
        if name != "sigma_target"
    }
    for n in range(2):
        fixed[f"sigma_target_{n}"] = jnp.array(params["sigma_target"])

    conditioned = handlers.substitute(common_lqg_model, data=fixed)
    trace = handlers.trace(conditioned).get_trace(x, BoundedActor)

    for n in range(2):
        site = trace[f"x_{n}"]
        ll = site["fn"].log_prob(site["value"])

        assert jnp.all(jnp.isfinite(ll))
        assert jnp.allclose(ll, model.log_likelihood(x[n]))
