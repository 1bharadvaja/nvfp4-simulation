import modal
import os
import subprocess
import shutil

# 1. Define the container image
# We use .add_local_dir() to inject your local code directly into the image's /workspace
image = (
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:24.03-py3")
    .pip_install("ninja", "pytest")
    .add_local_dir(".", remote_path="/workspace")
)

# 2. Define the app
app = modal.App("mxfp4-kernel-dev")


def run_command(name, command):
    print(f"▶ {name}...")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    if result.returncode != 0:
        print(f"❌ {name} failed with exit code {result.returncode}.")
        return False
    return True

# 3. Define the function
# Notice we no longer use `mounts=[]` here at all.
@app.function(
    gpu="H100", 
    image=image, 
    timeout=3600 # 1 hour timeout just in case
)
def compile_and_test():
    # Since the image baked the files in, we still want to copy them to a writable
    # /tmp/workspace just in case the base image layer makes /workspace read-only.
    print("📁 Copying files to writable container directory...")
    shutil.copytree("/workspace", "/tmp/workspace", dirs_exist_ok=True)
    os.chdir("/tmp/workspace")
    
    print("🚀 Starting compilation on H100...")
    
    if not run_command("Compiling CuTe kernel", ["pip", "install", "-v", "-e", "."]):
        return
        
    print("✅ Compilation successful.")
    if not run_command("Running stochastic accuracy tests", ["python", "-m", "pytest", "tests/test_mxfp4.py", "-v", "-s"]):
        return

    print("✅ Tests passed.")
    if not run_command("Running hardware speedup benchmark", ["python", "tests/benchmark.py"]):
        return

    print("✅ Benchmark complete.")
