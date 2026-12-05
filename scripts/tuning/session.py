"""One tuning run: the measurement budget, the cache, and the best-so-far history.

Every tuning method (the RL agent and the random search, hill climbing, Bayesian
optimization and portfolio baselines) measures through a Session, so all of them count
measurements the same way:
- measuring a config uses one measurement from the budget;
- measuring a config again is served from the cache and costs nothing;
- once the budget is spent, measuring a new config raises BudgetExhausted.

The evaluation metrics are read from the history afterwards.
"""


class BudgetExhausted(Exception):
    pass


class Session:
    def __init__(self, table, shape, budget):
        if budget < 1:
            raise ValueError("budget must be at least 1")
        self.table, self.shape, self.budget = table, shape, budget
        self.cache = {}          # config -> Measurement
        self.trace = []          # configs in the order they were measured (no cache hits)
        self.history = []        # history[n - 1] = best gflops after n measurements
        self.best_config = None

    @property
    def used(self):
        return len(self.trace)

    @property
    def remaining(self):
        return self.budget - self.used

    @property
    def exhausted(self):
        return self.used >= self.budget

    @property
    def best_gflops(self):
        return self.history[-1] if self.history else 0.0

    def measure(self, config):
        """Returns (measurement, new): new is False for a cache hit, which costs nothing."""
        if config in self.cache:
            return self.cache[config], False
        if self.exhausted:
            raise BudgetExhausted(f"all {self.budget} measurements used")
        m = self.table.lookup(self.shape, config)
        self.cache[config] = m
        self.trace.append(config)
        if m.gflops > self.best_gflops:
            self.best_config = config
        self.history.append(max(m.gflops, self.best_gflops))
        return m, True

    # Metrics, relative to the exhaustive best for the shape

    def fraction_of_best(self, after=None):
        """Best gflops found within the first `after` measurements (default: all used)
        as a fraction of the exhaustive best. A run that stopped early keeps its final best."""
        if not self.history:
            return 0.0
        n = len(self.history) if after is None else min(after, len(self.history))
        return self.history[n - 1] / self.table.best_gflops(self.shape)

    def measurements_to(self, fraction=0.9):
        """Fewest measurements after which the best found reached `fraction` of the
        exhaustive best, or None if this run never reached it."""
        target = fraction * self.table.best_gflops(self.shape)
        return next((n for n, g in enumerate(self.history, 1) if g >= target), None)
