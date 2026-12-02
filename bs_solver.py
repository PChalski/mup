import numba
import numpy as np
from PyMPDATA import Options, ScalarField, Solver, Stepper, VectorField, boundary_conditions
from PyMPDATA.impl.enumerations import ARG_DATA
from scipy.stats import norm

SIGMA, R, T = 0.3, 0.05, 1.0
K1, K2, K3 = 60.0, 100.0, 140.0


def call_payoff(S, K):
    return np.maximum(S - K, 0.0)


def butterfly_payoff(S):
    return call_payoff(S, K1) - 2 * call_payoff(S, K2) + call_payoff(S, K3)


def call_price(S, K, tau=T):
    if tau == 0:
        return call_payoff(S, K)
    d1 = (np.log(S / K) + (R + SIGMA**2 / 2) * tau) / (SIGMA * np.sqrt(tau))
    d2 = d1 - SIGMA * np.sqrt(tau)
    return S * norm.cdf(d1) - K * np.exp(-R * tau) * norm.cdf(d2)


def butterfly_price(S, tau=T):
    return call_price(S, K1, tau) - 2 * call_price(S, K2, tau) + call_price(S, K3, tau)


def grid(nx):
    half_width = 6 * SIGMA * np.sqrt(T)
    S = np.exp(np.linspace(np.log(K2) - half_width, np.log(K2) + half_width, nx))
    dx = np.log(S[1] / S[0])
    nt = int(np.ceil(T * SIGMA**2 / 2 / (0.25 * dx**2)))
    return S, nt


@numba.experimental.jitclass([
    ("dt", numba.float64),
    ("K", numba.float64),
    ("S_max", numba.float64),
    ("last", numba.int64),
    ("step", numba.int64),
])
class CallRightBoundary:
    def __init__(self, dt, K, S_max, last):
        self.dt = dt
        self.K = K
        self.S_max = S_max
        self.last = last
        self.step = 0

    def call(self, _, psi, step, index):
        self.step += 1
        tau = self.step * self.dt
        psi[index].field[ARG_DATA][self.last] = self.S_max * np.exp(-R * (T - tau)) - self.K * np.exp(-R * T)


class BlackScholesIntegrator:
    def __init__(self, *, S: np.ndarray, payoff, K: float = None):
        options = Options(
            n_iters=2,
            non_zero_mu_coeff=True,
            nonoscillatory=True,
            divergent_flow=True,
            infinite_gauge=True,
            third_order_terms=True,
        )
        self.S = S
        self.K = K
        self.dx = np.log(S[1] / S[0])
        self.last = S.size + options.n_halo - 1
        bc = (boundary_conditions.Extrapolated(),)
        self.solver = Solver(
            Stepper(options=options, n_dims=1),
            ScalarField(np.exp(-R * T) * payoff(S), options.n_halo, bc),
            VectorField((np.zeros(S.size + 1),), options.n_halo, bc),
        )

    def price(self, tau):
        return self.solver.advectee.get() * np.exp(R * (T - tau))

    def __call__(self, *, nt: int, n_out: int = 1):
        dt = T / nt
        self.solver.advector.get_component(0)[:] = (SIGMA**2 / 2 - R) * dt / self.dx
        mu = (SIGMA**2 / 2 * dt / self.dx**2,)
        post_step = None if self.K is None else CallRightBoundary(dt, self.K, self.S[-1], self.last)
        steps = np.linspace(0, nt, n_out + 1).astype(int)
        V = [self.price(0)]
        for start, stop in zip(steps[:-1], steps[1:]):
            self.solver.advance(n_steps=stop - start, mu_coeff=mu, post_step=post_step)
            V.append(self.price(stop * dt))
        return steps * dt, np.array(V)
