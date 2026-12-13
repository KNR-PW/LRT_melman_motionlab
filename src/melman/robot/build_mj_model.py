from pathlib import Path

import trimesh
import xacrodoc as xd

REPO_ROOT = Path(__file__).resolve().parents[3]
DESCRIPTION_DIR = REPO_ROOT.parent / "LRT_ros2_humanoid_virtual_twin"
XACRO_FILE = DESCRIPTION_DIR / "ros2_humanoid_virtual_twin" / "description" / "robot.urdf.xacro"
OUT_DIR = REPO_ROOT / "assets" / "melman"

SUBARGS = {
    "use_gazebo": "false",
    "use_gazebo_link_physics_coefficients": "false",
    "use_gazebo_joint_physics_coefficients": "false",
    "use_URDF_joint_dynamics_coefficients": "false",
    "use_simple_collision": "true",
}

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    xd.packages.look_in([str(DESCRIPTION_DIR)])
    doc = xd.XacroDoc.from_file(str(XACRO_FILE), subargs=SUBARGS)

    doc.localize_assets(str(OUT_DIR / "meshes"))

    'MESH SIMPLIFICATION DUE TO MUJOCO LIMITS'
    for path in sorted(Path(OUT_DIR / "meshes").glob("*.stl")):
        mesh = trimesh.load(path)
        if len(mesh.faces) <= 20000:
            continue
        simplified = mesh.simplify_quadric_decimation(face_count=20000)
        simplified.export(path)
        
    doc.to_urdf_file(str(OUT_DIR / "melman.urdf"), relative_paths=True)
    doc.to_mjcf_file(str(OUT_DIR / "melman_raw.xml"), strippath="true", meshdir="meshes", discardvisual="false", fusestatic="false")

if __name__ == "__main__":
    main()