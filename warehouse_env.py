import numpy as np

class WarehouseEnv:
    def __init__(self):
        self.max_days = 30
        self.max_order = 100
        self.reset()

    def reset(self):
        self.day = 0
        self.stock = 50
        self.done = False

        self.holding_cost = 1.0
        self.stockout_penalty = 5.0
        self.selling_price = 10.0

        return self.state()

    def state(self):
        return {
            "day": self.day,
            "current_stock": self.stock,
            "demand_forecast": self._forecast(),
            "holding_cost": self.holding_cost,
            "stockout_penalty": self.stockout_penalty
        }

    def step(self, action):
        if self.done:
            raise Exception("Episode finished. Call reset().")

        action = max(0, min(self.max_order, action))
        self.stock += action

        demand = self._get_demand()

        sales = min(self.stock, demand)
        unmet_demand = max(0, demand - self.stock)

        self.stock -= sales

        revenue = sales * self.selling_price
        holding_cost = self.stock * self.holding_cost
        penalty = unmet_demand * self.stockout_penalty

        reward = revenue - holding_cost - penalty

        self.day += 1

        if self.day >= self.max_days:
            self.done = True

        return self.state(), reward, self.done, {
            "demand": demand,
            "sales": sales,
            "unmet_demand": unmet_demand
        }

    def _get_demand(self):
        return np.random.randint(20, 80)

    def _forecast(self):
        return np.random.randint(30, 70)


# Example usage
if __name__ == "__main__":
    env = WarehouseEnv()
    state = env.reset()
    done = False

    while not done:
        action = np.random.randint(0, 100)
        next_state, reward, done, info = env.step(action)
        print(f"Day {state['day']} | Action: {action} | Reward: {reward}")
        state = next_state
