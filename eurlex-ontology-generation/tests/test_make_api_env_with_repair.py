"""scripts/make_api_env_with_repair.py: an API env also puts the repair check on the API."""
import importlib.util
import shutil
from pathlib import Path

from kedro.config import OmegaConfigLoader

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "make_api_env_with_repair", ROOT / "scripts" / "make_api_env_with_repair.py"
)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def _params(conf: Path, env: str) -> dict:
    return OmegaConfigLoader(str(conf), base_env="base", default_run_env=env)["parameters"]


def test_api_env_repair_follows_the_api_backend(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "conf" / "base", tmp_path / "conf" / "base")
    monkeypatch.chdir(tmp_path)

    base = _params(tmp_path / "conf", "base")
    assert base["ontology_generation"]["repair"]["llm"]["llm_backend"]["provider"] == "ollama"

    script.main(["--env", "api_test", "--backend", "deepseek", "--model", "deepseek-v4-pro",
                 "--agent-skills-dir", "agent_skills_lib002"])
    params = _params(tmp_path / "conf", "api_test")

    # make_api_env.py ran with every flag: the steps and the agent are on the API
    assert params["ontology_generation"]["model"] == "deepseek-v4-pro"
    assert params["ontology_agent"]["skills_dir"] == "agent_skills_lib002"
    # the repair check of generation and revision is on the same API, the rest of the block as in base
    for step in ("ontology_generation", "ontology_revision"):
        repair = params[step]["repair"]
        assert repair["llm"]["model"] == "deepseek-v4-pro"
        assert repair["llm"]["llm_backend"]["provider"] == "openai_compatible"
        assert repair["llm"]["llm_backend"]["api_key_env"] == "DEEPSEEK_API_KEY"
        assert repair["enabled"] == base[step]["repair"]["enabled"]
        assert repair["llm"]["num_predict"] == base[step]["repair"]["llm"]["num_predict"]
    # base is untouched
    assert _params(tmp_path / "conf", "base")["ontology_generation"]["repair"] == base["ontology_generation"]["repair"]


def test_api_env_repair_on_claude(tmp_path, monkeypatch):
    """make_api_env.py's backend text is a template (Claude's thinking line per model); the repair
    check still gets the Claude profile exactly as written to the env's globals."""
    shutil.copytree(ROOT / "conf" / "base", tmp_path / "conf" / "base")
    monkeypatch.chdir(tmp_path)
    script.main(["--env", "api_test", "--backend", "claude", "--model", "claude-sonnet-5-5"])
    params = _params(tmp_path / "conf", "api_test")
    assert params["ontology_generation"]["llm_backend"]["provider"] == "anthropic"
    for step in ("ontology_generation", "ontology_revision"):
        llm = params[step]["repair"]["llm"]
        assert llm["model"] == "claude-sonnet-5-5"
        assert llm["llm_backend"]["provider"] == "anthropic"
        assert llm["llm_backend"]["api_key_env"] == "ANTHROPIC_API_KEY"
        assert llm["llm_backend"]["thinking"] == {"type": "between_tools"}


def test_repair_model_can_differ(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "conf" / "base", tmp_path / "conf" / "base")
    monkeypatch.chdir(tmp_path)
    script.main(["--env", "api_test", "--backend", "deepseek", "--model", "deepseek-v4-pro",
                 "--repair-model", "deepseek-v4-flash"])
    params = _params(tmp_path / "conf", "api_test")
    assert params["ontology_generation"]["model"] == "deepseek-v4-pro"
    assert params["ontology_revision"]["repair"]["llm"]["model"] == "deepseek-v4-flash"
