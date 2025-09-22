import numpy as np

class ProductEnvironment:
    """
    Multi-product dynamic pricing environment
    """
    def __init__(self, product_data):
        """
        product_data: dict of products with keys:
        price, cost, demand, elasticity
        """
        self.products = product_data
        self.reset()

    def reset(self):
        self.current_prices = {p: self.products[p]['price'] for p in self.products}
        self.current_demand = {p: self.products[p]['demand'] for p in self.products}
        return self.get_state()

    def get_state(self):
        """Return discretized demand levels"""
        state = {}
        for p in self.products:
            d = self.current_demand[p]
            thresholds = np.linspace(0.7, 1.3, 5)
            level = 0
            for i, t in enumerate(thresholds):
                if d < t * self.products[p]['demand']:
                    level = i
                    break
            state[p] = level
        return state

    def step(self, actions):
        """
        actions: dict {product: delta_price}
        returns: rewards dict
        """
        rewards = {}
        for p, delta in actions.items():
            new_price = self.current_prices[p] + delta
            demand = self.current_demand[p] + self.products[p]['elasticity'] * delta
            profit = max(0, (new_price - self.products[p]['cost']) * demand)
            rewards[p] = profit
            self.current_prices[p] = new_price
            self.current_demand[p] = demand
        return rewards
