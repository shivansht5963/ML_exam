import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from exam_ml.cli.main import app


@pytest.fixture
def gpu_boundary(monkeypatch):
    # Simulate the GPU boundary while exercising the real CLI, prompt, decode and scoring.
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "test GPU"),
        float16="fp16",
        inference_mode=nullcontext,
        __version__="test",
    )
    processor = MagicMock()
    inputs = MagicMock()
    inputs.input_ids = np.array([[1, 2, 3]])
    processor.return_value.to.return_value = inputs
    processor.decode.return_value = "the cat"
    model = MagicMock()
    model.config._commit_hash = "test-revision"
    model.generate.return_value = np.array([[1, 2, 3, 4, 5]])
    transformers = MagicMock()
    transformers.__version__ = "test"
    transformers.AutoProcessor.from_pretrained.return_value = processor
    transformers.Qwen3VLForConditionalGeneration.from_pretrained.return_value.eval.return_value = (
        model
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    return processor, transformers


@pytest.mark.parametrize(
    ("reference", "expected"),
    [(None, None), ("the cat\n", (1, 0, 0)), ("the bat", (0, 1 / 7, 1 / 2))],
)
def test_kaggle_infer_and_score(tmp_path, gpu_boundary, reference, expected):
    processor, _ = gpu_boundary
    page = tmp_path / "page.png"
    Image.new("L", (48, 64)).save(page)
    args = ["infer", str(page), "--runtime", "kaggle"]
    if reference is not None:
        ref_file = tmp_path / "reference.txt"
        ref_file.write_text(reference, encoding="utf-8-sig")
        args.extend(["--reference-file", str(ref_file)])
    response = CliRunner().invoke(app, args)
    assert response.exit_code == 0, response.exception
    report = json.loads(response.output)
    assert report["predicted_text"] == "the cat"
    assert report["model_name"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert processor.call_args.kwargs["images"][0].size == (48, 64)
    assert processor.apply_chat_template.call_args.args[0] == [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": report["metadata"]["prompt"]},
            ],
        }
    ]
    processor.decode.assert_called_once_with(
        [4, 5], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    if expected is None:
        assert report["metrics"] is None
    else:
        scores = report["metrics"]
        assert (scores["page_exact_match_accuracy"], scores["cer"], scores["wer"]) == pytest.approx(
            expected, abs=1e-6
        )


def test_batch_pairs_each_reference_and_loads_model_once(tmp_path, gpu_boundary, monkeypatch):
    from exam_ml.cli import gnhk
    from exam_ml.data.gnhk import LabeledPage

    def test_pages(directory, offset, count):
        assert (offset, count) == (4, 2)
        directory.mkdir()
        for i, text in enumerate(("the cat", "a"), start=offset):
            path = directory / f"{i}.jpg"
            Image.new("RGB", (40 + i, 64)).save(path)
            yield LabeledPage(i, path.name, path, text, "test-revision")

    monkeypatch.setattr(gnhk, "load_test_pages", test_pages)
    processor, transformers = gpu_boundary
    processor.decode.side_effect = ["the cat", "b"]
    gnhk.run(pages=2, offset=4, output_dir=tmp_path)
    (folder,) = tmp_path.iterdir()
    records = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
    assert [(r["row_index"], r["reference_text"], r["predicted_text"]) for r in records] == [
        (4, "the cat", "the cat"),
        (5, "a", "b"),
    ]
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["cer"] == 1 / 8
    assert summary["wer"] == 1 / 3
    assert summary["page_exact_match_accuracy"] == 0.5
    transformers.Qwen3VLForConditionalGeneration.from_pretrained.assert_called_once()
    transformers.AutoProcessor.from_pretrained.assert_called_once()
    assert [call.kwargs["images"][0].width for call in processor.call_args_list] == [44, 45]
    for call in processor.apply_chat_template.call_args_list:
        assert call.args[0][0]["content"] == [
            {"type": "image"},
            {"type": "text", "text": records[0]["metadata"]["prompt"]},
        ]
