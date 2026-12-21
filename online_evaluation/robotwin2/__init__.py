"""RoboTwin2 adapter used by RoboTwin's ``script/eval_policy.py``."""

from .model_wrapper import Model, build_eval_args, create_model


def get_model(user_args):
    """Build a GeomVLA policy from RoboTwin's merged deployment config."""
    return create_model(build_eval_args(user_args))


def _with_tcp_pose(task_env, observation):
    endpose = observation.setdefault("endpose", {})
    endpose["left_tcp_pose"] = task_env.robot.get_left_tcp_pose()
    endpose["right_tcp_pose"] = task_env.robot.get_right_tcp_pose()
    return observation


def eval(task_env, model, observation):
    """Predict and execute one action chunk (``ee`` or joint ``qpos`` control)."""
    if model._latest_obs is None:
        model.update_obs(_with_tcp_pose(task_env, observation))
    for action in model.get_action(task_env.get_instruction()):
        task_env.take_action(action, action_type=model.action_type)
        if task_env.eval_success:
            break
        model.update_obs(_with_tcp_pose(task_env, task_env.get_obs()))


def reset_model(model):
    """Reset observation history between episodes."""
    model.reset_obs()


__all__ = [
    "Model",
    "build_eval_args",
    "create_model",
    "eval",
    "get_model",
    "reset_model",
]
