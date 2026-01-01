import re 

def file_to_string(filename):
    with open(filename, 'r') as file:
        return file.read()
    
def extract_task_code(filename):
    in_code = False
    in_task = False
    task_string = ''
    reward_string = ''
    with open(filename, 'r') as file:
        for line in file:
            # Skip leading comments (lines starting with '#')
            if not in_code and line.lstrip().startswith('#'):
                continue
            
            # Start adding lines to code_string once we've found a non-commented line
            if not in_code and not line.lstrip().startswith('#'):
                in_code = True
                in_task = True
            # Stop adding lines once we've found a line with multiple '#'
            if in_code and line.count('#') > 1:
                in_task = False
                continue
                # reward_string += line
                # break
            
            # Add line to code_string
            if in_code and in_task:
                task_string += line
            else:
                reward_string += line    
    return task_string, reward_string

def extract_observation_code(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()

    function_code = ''
    function_started = False

    for line in lines:
        if re.match(r'def .+observations.+\(.*\):', line):
            function_started = True
            print(line)
        if function_started:
            function_code += line

            if line.strip() == '':
                function_started = False

    return function_code

def extract_observation_functions(filename, task='ant'):
    with open(filename, 'r') as f:
        lines = f.readlines()

    functions = []
    function_lines = []
    indent = 0

    for line in lines:
        stripped_line = line.lstrip()
        current_indent = len(line) - len(stripped_line)

        if current_indent < indent:  # if the indent decreases, we've left the function
            if function_lines:  # if there are lines saved, we save the function
                functions.append(''.join(function_lines))
                function_lines = []  # clear function lines

        if re.match(r'def .+ant_observations.+\(.*\):', stripped_line):
            indent = current_indent
            function_lines.append(line)  # save function line
        elif function_lines:  # if we're in the function, save lines
            function_lines.append(line)

    # handle case where the file ends but we're still in a function
    if function_lines:
        functions.append(''.join(function_lines))

    return '\n'.join(functions)

import ast

def get_function_signature(code_string):
    # Parse the code string into an AST
    module = ast.parse(code_string)

    # Find the function definitions
    function_defs = [node for node in module.body if isinstance(node, ast.FunctionDef)]

    # If there are no function definitions, return None
    if not function_defs:
        return None

    # For simplicity, we'll just return the signature of the first function definition
    function_def = function_defs[0]

    input_lst = []
    # Construct the function signature (within object class)
    signature = function_def.name + '(self.' + ', self.'.join(arg.arg for arg in function_def.args.args) + ')'
    for arg in function_def.args.args:
        input_lst.append(arg.arg)
    return signature, input_lst

def strip_comments(code_string: str) -> str:
    lines = code_string.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if "#" in line:
            line = line.split("#", 1)[0].rstrip()
        if line.strip():
            cleaned.append(line)
    return "\n".join(cleaned)

if __name__ == "__main__":
    import logging 
    response_cur = """```python
import torch
from typing import Tuple, Dict

@torch.jit.script
def compute_reward(
    object_rot: torch.Tensor,          # (num_envs, 4): quaternion (x, y, z, w)
    goal_rot: torch.Tensor,            # (num_envs, 4): quaternion (x, y, z, w)
    object_angvel: torch.Tensor,       # (num_envs, 3): angular velocity
    fingertip_pos: torch.Tensor,       # (num_envs, num_fingertips, 3): for encouraging contact
    object_pos: torch.Tensor           # (num_envs, 3): for stability/penalty terms if needed
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Utilities for torcscript quaternion calculations
    def quat_conjugate(q):
        # q: (..., 4) x,y,z,w
        return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)
    
    def quat_mul(q, r):
        # Hamilton product of two quaternions.
        assert q.shape[-1] == 4 and r.shape[-1] == 4
        x1, y1, z1, w1 = q.unbind(-1)
        x2, y2, z2, w2 = r.unbind(-1)
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        return torch.stack((x, y, z, w), dim=-1)
    
    def quat_diff_deg(q1, q2):
        # Smallest angle (deg) between orientations q1 and q2
        # Returns (num_envs,)
        q1_conj = quat_conjugate(q1)
        q_rel = quat_mul(q2, q1_conj)
        q_rel = q_rel / torch.norm(q_rel, dim=-1, keepdim=True)
        angle_rad = 2.0 * torch.atan2(torch.norm(q_rel[..., :3], dim=-1), torch.abs(q_rel[..., 3]))
        angle_deg = angle_rad * 180.0 / 3.141592653589793
        # shortest arc (if angle > 180°, take 360°-angle)
        angle_deg = torch.where(angle_deg > 180, 360.0 - angle_deg, angle_deg)
        return angle_deg

    device = object_rot.device

    # === (1) Orientation matching reward ===
    # Compute angle difference between object and goal orientation in degrees
    rot_err_deg = quat_diff_deg(object_rot, goal_rot)    # (num_envs,)
    # Exponential transformation: reward near 1 if close
    orientation_temperature: float = 5.0
    orientation_reward = torch.exp(-rot_err_deg / orientation_temperature)

    # === (2) Angular velocity penalty ===
    # Penalize spinning too quickly (if not needed)
    angvel_norm = torch.norm(object_angvel, dim=-1)
    angvel_target: float = 1.0      # ideal angular speed magnitude (low by default)
    angvel_temperature: float = 1.0
    angvel_penalty = torch.exp(-(angvel_norm - angvel_target).clamp(min=0) / angvel_temperature)

    # === (3) Fingertip contact encouragement ===
    # Encourage fingertips being close to object (avoid dropping/dead contact)
    # We'll compute distance from each fingertip to object center and reward if < threshold
    contact_threshold: float = 0.09   # ~9cm, tune if needed
    dist_finger_to_obj = torch.norm(fingertip_pos - object_pos.unsqueeze(1), dim=-1)  # (num_envs, num_fingertips)
    contact_reward_per_finger = (dist_finger_to_obj < contact_threshold).float()
    contact_reward = contact_reward_per_finger.mean(dim=-1)

    # === (4) Total reward as weighted sum ===
    # Weighted sum, main signal is orientation, then contact, then small penalty for excessive spin
    total_reward = (
        3.0 * orientation_reward +   # strongest driver
        0.5 * contact_reward +       # encourage holding/grasping
        0.3 * angvel_penalty         # stable/low penalty by default, agent can learn to spin fast if needed
    )

    reward_components = {
        "orientation_reward": orientation_reward,
        "contact_reward": contact_reward,
        "angvel_penalty": angvel_penalty,
    }
    return total_reward, reward_components
```"""


    patterns = [
        r'```python(.*?)```',
        r'```(.*?)```',
        r'"""(.*?)"""',
        r'""(.*?)""',
        r'"(.*?)"',
    ]
    for pattern in patterns:
        code_string = re.search(pattern, response_cur, re.DOTALL)
        if code_string is not None:
            code_string = code_string.group(1).strip()
            print(code_string)
            break
    code_string = response_cur if not code_string else code_string

    # Remove unnecessary imports
    lines = code_string.split("\n")
    for i, line in enumerate(lines):
        if line.strip().startswith("def compute_reward"):
            code_string = "\n".join(lines[i:])
            
    # Add the Eureka Reward Signature to the environment code
    try:
        gpt_reward_signature, input_lst = get_function_signature(code_string)
    except Exception as e:
        logging.info(f"Iteration {iter}: Code Run {response_id} cannot parse function signature!")