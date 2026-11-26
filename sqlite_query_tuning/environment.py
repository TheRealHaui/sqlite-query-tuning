from verifiers import v1 as vf


class SQLitePerfTuneEnvConfig(vf.EnvConfig):

    # Note: the tuneragent field gets reused in class SQLitePerfTuneEnv and
    # must have the same name there because otherwise the program
    # will fail. Further, it defines which agent actually gets used

    tuneragent: vf.AgentConfig = vf.AgentConfig()


class SQLitePerfTuneEnv(vf.Env[SQLitePerfTuneEnvConfig]):

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        await agents.tuneragent.run(task)


