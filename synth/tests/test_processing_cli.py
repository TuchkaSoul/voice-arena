from pathlib import Path

import numpy as np
import soundfile as sf

from main import main


def test_processing_cli(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "presets" / "open"
    directory.mkdir(parents=True)
    (directory / "demo.yaml").write_text(
        "engine: piper\nprocessing: [{type: tempo, enabled: false}]\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    source, output = Path("source.wav"), Path("results/out.wav")
    signal = np.array([[.125, -.25], [.5, 0]], dtype=np.float32)
    sf.write(source, signal, 22050, subtype="FLOAT")

    def run(*args):
        monkeypatch.setattr("sys.argv", ["main.py", *args])
        return main()

    assert run("effects") == 0
    assert "pitch" in capsys.readouterr().out
    assert run("validate-processing", "--preset", "demo") == 0
    assert "tempo [выкл.]" in capsys.readouterr().out
    assert run("process", "--preset", "demo", "--src", str(source), "--out", str(output)) == 0
    assert sf.info(output).subtype == "FLOAT"
    audio, sr = sf.read(output, dtype="float32")
    assert sr == 22050
    np.testing.assert_array_equal(audio, signal)
    assert run("process", "--preset", "demo", "--src", str(source), "--out", str(source)) == 2
