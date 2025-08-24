import subprocess, sys, os

def test_tokenize_empty():
    
    cmd = [sys.executable, "main.py", "tokenize", "--text", ""]
    proc = subprocess.run(cmd, cwd=os.path.dirname(__file__)+"/..", capture_output=True, text=True)
    assert proc.returncode == 0
    assert "Tokenizer Comparison" in proc.stdout
