from citylearn.agents.base import BaselineAgent as Agent
from citylearn.citylearn import CityLearnEnv


if __name__=="__main__":
    # initialize
    env = CityLearnEnv('ca_alameda_county_neighborhood', central_agent=True)
    model = Agent(env)

    # step through environment and apply agent actions
    observations, _ = env.reset()

    while not env.terminated:
        actions = model.predict(observations)
        observations, reward, info, terminated, truncated = env.step(actions)

    # test
    kpis = model.env.evaluate()
    kpis = kpis.pivot(index='cost_function', columns='name', values='value').round(3)
    kpis = kpis.dropna(how='all')
    print(kpis)