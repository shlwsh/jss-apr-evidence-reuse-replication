"""在已有 Docker 镜像内检查公开框架的离线代理循环，不调用推理服务。"""
from __future__ import annotations

import argparse
import importlib.metadata
import subprocess


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="本机已有镜像的完整 sha256 ID")
    parser.add_argument("--cwd", default="/", help="容器内已有工作目录")
    args = parser.parse_args()
    if not args.image.startswith("sha256:") or len(args.image) != 71:
        parser.error("--image 须为完整 sha256 镜像 ID")

    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.models.test_models import DeterministicModel, make_output

    env = None
    try:
        env = DockerEnvironment(
            image=args.image, cwd=args.cwd,
            run_args=["--rm", "--pull=never", "--network=none", "--cap-drop=ALL",
                      "--security-opt=no-new-privileges", "--pids-limit=128"],
        )
        inspected = subprocess.run(
            ["docker", "inspect", "--format", "{{.HostConfig.NetworkMode}}", env.container_id],
            capture_output=True, text=True, check=True,
        )
        if inspected.stdout.strip() != "none":
            raise RuntimeError("容器网络隔离未生效")
        test_model = DeterministicModel(
            outputs=[make_output("", [{"command":
                "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nOFFLINE_SMOKE_OK\\n'"}], cost=0.0)],
            cost_per_call=0.0,
        )
        agent = DefaultAgent(test_model, env, system_template="Offline framework smoke",
                             instance_template="{{ task }}", step_limit=2, cost_limit=0)
        result = agent.run("Offline framework smoke")
        if (result.get("exit_status") != "Submitted"
                or result.get("submission", "").strip() != "OFFLINE_SMOKE_OK"):
            raise RuntimeError("离线框架循环未成功完成")
        print("mini-swe-agent {}: offline Docker smoke PASS; real model calls: 0".format(
            importlib.metadata.version("mini-swe-agent")))
        return 0
    finally:
        if env is not None and env.container_id:
            subprocess.run(["docker", "rm", "-f", env.container_id],
                           capture_output=True, text=True, check=True)
            env.container_id = None


if __name__ == "__main__":
    raise SystemExit(main())
