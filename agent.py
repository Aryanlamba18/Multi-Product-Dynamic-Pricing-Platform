import numpy as np

class MultiProductQLAgent:
    def __init__(self, product_data, num_states=5, num_actions=5,
                 learning_rate=0.1, discount_factor=0.9, exploration_prob=0.3,
                 max_price_change=50):
        self.product_data = product_data
        self.products = list(product_data.keys())
        self.num_states = num_states
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_prob = exploration_prob
        self.max_price_change = max_price_change
        self.q_tables = {p: np.zeros((num_states, num_actions)) for p in self.products}
        self.is_trained = False
        self.episode_rewards = []
        self.best_prices = []

    def choose_action(self, state, product, exploration_prob):
        if np.random.rand() < exploration_prob:
            return np.random.randint(self.num_actions)
        else:
            return np.argmax(self.q_tables[product][state])

    def action_to_delta(self, action):
        return ((action - 2)/2) * self.max_price_change

    def train(self, env, num_episodes=500, max_steps=50):
        for episode in range(num_episodes):
            state_dict = env.reset()
            total_reward = 0
            best_price_episode = {p: env.current_prices[p] for p in self.products}
            exploration_prob = self.exploration_prob * (0.99 ** episode)

            for step in range(max_steps):
                actions = {}
                for p in self.products:
                    state = state_dict[p]
                    action = self.choose_action(state, p, exploration_prob)
                    actions[p] = self.action_to_delta(action)

                rewards = env.step(actions)
                total_reward += sum(rewards.values())
                next_state_dict = env.get_state()

                for p in self.products:
                    state = state_dict[p]
                    next_state = next_state_dict[p]
                    action = np.argmax(self.q_tables[p][state])
                    self.q_tables[p][state, action] += self.learning_rate * (
                        rewards[p] + self.discount_factor * np.max(self.q_tables[p][next_state])
                        - self.q_tables[p][state, action]
                    )

                    if rewards[p] > self.calculate_reward(env, p, best_price_episode[p]):
                        best_price_episode[p] = env.current_prices[p]

                state_dict = next_state_dict

            self.episode_rewards.append(total_reward)
            self.best_prices.append(best_price_episode)

        self.is_trained = True
        print("Training completed.")

    def calculate_reward(self, env, product, price):
        demand = env.current_demand[product] + env.products[product]['elasticity']*(price - env.current_prices[product])
        profit = max(0, (price - env.products[product]['cost'])*demand)
        return profit

    def predict(self, product, price, demand):
        if not self.is_trained:
            return "Model not trained yet."
        state = self.demand_level(product, demand)
        action = np.argmax(self.q_tables[product][state])
        return price + self.action_to_delta(action)

    def demand_level(self, product, demand):
        thresholds = np.linspace(0.7, 1.3, self.num_states)
        level = 0
        for i, t in enumerate(thresholds):
            if demand < t * self.product_data[product]['demand']:
                level = i
                break
        return level
