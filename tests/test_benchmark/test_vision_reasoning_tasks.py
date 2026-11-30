"""CharXiv reasoning questions and BabyVision: manifests, prompts and the rule-based graders."""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from evalrx.benchmark import tasks as T
from evalrx.benchmark.scoring import answer_key, score_output, sequence_form, sequence_key
from evalrx.benchmark.tasks import babyvision, charxiv

# ── item sequences ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("answer, form", [
    ("(4,7)", "4 7"), ("4, 7", "4 7"), ("Row 4 Column 7", "4 7"), ("Fourth row, seventh column", "4 7"),
    ("the 4th row and the 7th column", "4 7"), ("(04, 7).", "4 7"),
    ("(1,12)", "1 12"), ("(11,2)", "11 2"),                       # digits are not run together
    ("13", "13"), ("13.0", "13"), ("2.50", "2.5"),
    ("2,N,Z,S", "2 n z s"), ("AN APPLE", "an apple"), ("A", "a"),
    ("8−5=3", "8 5 = 3"), (">", ">"), ("=", "="),
    ("1-C, 2-G, 3-D", "1-c,2-g,3-d"), ("3-D,1-C,2-G", "1-c,2-g,3-d"),      # pairings: any order
    ("A - Blue, B - Yellow", "a-blue,b-yellow"),
    ("4-11", "4 11"), ("(1,3)-(3,1)", "1 3 3 1"),                 # one pairing, a pair of positions: sequences
    ("2,3,5", "2 3 5"), ("5,3,2", "5 3 2"),                       # a plain list keeps its order
    ("", ""), ("()", ""),
])
def test_sequence_form(answer, form):
    assert sequence_form(answer) == form


def test_a_pairing_keeps_the_order_of_its_two_sides():
    assert sequence_form("1-C, 2-G") != sequence_form("C-1, G-2")


def test_sequence_key_reads_the_boxed_answer_then_the_final_answer():
    assert sequence_key("The odd one is at row 3.\n\\boxed{(4,7)}") == "4 7"
    assert sequence_key("first \\boxed{(1,1)} then \\boxed{Row 4 Column 7}") == "4 7"
    assert sequence_key("Let me count.\nAnswer: 13") == "13"
    assert sequence_key("(4, 7)") == "4 7"
    assert sequence_key("") == ""


def test_item_sequence_is_scored_and_keyed_by_the_form():
    assert score_output("item_sequence", "Row 4, Column 7", "(4,7)")
    assert not score_output("item_sequence", "(7,4)", "(4,7)")
    assert not score_output("item_sequence", "(1,12)", "(11,2)")
    assert score_output("item_sequence", "2-G, 1-C", "1-C,2-G")
    assert not score_output("item_sequence", "", "(4,7)")
    assert not score_output("item_sequence", "()", "(4,7)")
    assert answer_key("item_sequence", "Row 4, Column 7") == answer_key("item_sequence", "(4,7)") == "4 7"
    assert answer_key("item_sequence", "") == ""


# ── CharXiv ──────────────────────────────────────────────────────────────────


def _charxiv_table(n):
    import pyarrow as pa

    types = [1, 2, 3, 4]
    golds = {1: "Joint-CNN", 2: "Yes", 3: "10^-1", 4: "3"}
    return pa.table({
        "image": [{"bytes": f"jpeg-{i}".encode(), "path": f"{i}.jpg"} for i in range(n)],
        "category": ["cs"] * n, "year": ["20"] * n, "original_id": [f"2004.{i:05d}" for i in range(n)],
        "figure_path": [f"images/{i * 3}.jpg" for i in range(n)],
        "num_subplots": [str(1 + i % 3) for i in range(n)],
        "reasoning_q": [f"Question {i}?" for i in range(n)],
        "reasoning_q_source": [1 + i % 3 for i in range(n)],
        "reasoning_a": [golds[types[i % 4]] for i in range(n)],
        "reasoning_a_type": [types[i % 4] for i in range(n)],
    })


def test_charxiv_is_registered():
    task = T.get("charxiv_rq")
    assert (task.modality, task.kind, task.default_limit, task.val_limit) == ("vlm", "exact_or_numeric", 1000, 0)
    assert "charxiv_rq" in T.names("vlm") and T.DEFAULT_TASK["vlm"] == "chartqa"


def test_charxiv_prompt_carries_the_instruction_of_the_answer_type():
    text = charxiv.task_prompt("Which model is best?  ", 1)
    assert text.startswith("Which model is best?\n* Your final answer must be grounded to some text")
    assert text.endswith("\n" + charxiv.DIRECT)
    assert charxiv.task_prompt("How many?", 4) == "How many?\n" + charxiv.DIRECT    # no instruction in the data
    assert "one of the options" in charxiv.task_prompt("q", 2) and "number" in charxiv.task_prompt("q", 3)


@pytest.mark.parametrize("gold, answers", [
    ("Joint-CNN", ["Joint-CNN"]), ("40,000", ["40,000"]), ("0.3", ["0.3"]),
    ("10^-1", ["10^-1", "0.1"]), ("10^2", ["10^2", "100"]), ("10^-6", ["10^-6", "0.000001"]),
    ("1e+06", ["1e+06", "1000000"]), ("30, 40", ["30, 40"]),
])
def test_charxiv_golds_in_power_notation_get_a_plain_form(gold, answers):
    assert charxiv.answers_of(gold) == answers


def test_charxiv_download_freezes_the_split_in_a_seeded_order(tmp_path, monkeypatch):
    monkeypatch.setattr(charxiv, "_table", lambda: _charxiv_table(12))
    summary = charxiv.download(tmp_path / "c", limit=1000, seed=3)
    rows = T.load_rows(tmp_path / "c" / "manifest.json")
    assert summary["kept"] == len(rows) == 12
    assert sorted(r["source_index"] for r in rows) == list(range(12))
    assert [r["source_index"] for r in rows] != list(range(12))                  # shuffled
    charxiv.download(tmp_path / "d", limit=5, seed=3)
    assert [r["id"] for r in T.load_rows(tmp_path / "d" / "manifest.json")] == [r["id"] for r in rows[:5]]
    row = next(r for r in rows if r["source_index"] == 2)                        # answer type 3
    assert row["id"] == "charxiv-val-6" and row["image"] == "images/charxiv-val-6.jpg"
    assert (tmp_path / "c" / row["image"]).read_bytes() == b"jpeg-2"             # the chart's own bytes
    assert row["answers"] == ["10^-1", "0.1"] and row["numeric_tolerance"] == 0.0
    assert row["metadata"] == {"answer_type": "number_in_chart", "question_source": 3, "category": "cs",
                               "year": "20", "arxiv_id": "2004.00002", "num_subplots": 3}
    charxiv.download(tmp_path / "e", limit=1000, seed=3, exclude_ids={"charxiv-val-6"})
    assert "charxiv-val-6" not in {r["id"] for r in T.load_rows(tmp_path / "e" / "manifest.json")}


def test_charxiv_cases_are_scored_without_tolerance(tmp_path, monkeypatch):
    monkeypatch.setattr(charxiv, "_table", lambda: _charxiv_table(4))
    charxiv.download(tmp_path / "c", limit=1000, seed=0)
    batch, _ = T.build_cases(T.get("charxiv_rq"), tmp_path / "c" / "manifest.json")
    by_type = {c.metadata["answer_type"]: c for c in batch}
    power, count, text = by_type["number_in_chart"], by_type["number_in_general"], by_type["text_in_chart"]
    assert T.score_case(power, "0.1") and T.score_case(power, "10^-1") and not T.score_case(power, "0.11")
    assert T.score_case(count, "3") and T.score_case(count, "3.0") and not T.score_case(count, "3.1")
    assert T.score_case(text, "Joint-CNN") and not T.score_case(text, "Ft-CNN")


# ── BabyVision ───────────────────────────────────────────────────────────────

RECORDS = [
    {"taskId": "1", "type": "Fine-grained Discrimination", "subtype": "Find the different",
     "image": "images/a.png", "question": "Which row and column? ", "ansType": "blank", "options": [],
     "choiceAns": "", "blankAns": "(4,7)", "coT": "the reference solution"},
    {"taskId": "2", "type": "Visual Tracking", "subtype": "Connect the lines", "image": "images/b.jpg",
     "question": "Match them.", "ansType": "blank", "options": [], "choiceAns": "", "blankAns": "1-C,2-G",
     "coT": "the reference solution"},
    {"taskId": "3", "type": "Spatial Perception", "subtype": "3D Views", "image": "images/c.png",
     "question": "Which view?", "ansType": "choice", "options": ["Left one", "Middle one", "Right one"],
     "choiceAns": 2, "blankAns": "", "coT": "the reference solution"},
    {"taskId": "4", "type": "Visual Pattern Recognition", "subtype": "Logic Patterns", "image": "images/d.png",
     "question": "Which fits?", "ansType": "choice", "options": ["A", "B", "C", "D", "E", "F"],
     "choiceAns": "0", "blankAns": "", "coT": "the reference solution"},
]


def _archive_bytes(records=RECORDS):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("babyvision_data/meta_data.jsonl", "\n".join(json.dumps(r) for r in records) + "\n")
        archive.writestr("__MACOSX/babyvision_data/._meta_data.jsonl", "junk")
        for record in records:
            archive.writestr(f"babyvision_data/{record['image']}", f"pixels-{record['taskId']}")
    return buffer.getvalue()


@pytest.fixture()
def archive(monkeypatch):
    import hashlib

    data = _archive_bytes()
    monkeypatch.setattr(babyvision, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())

    def no_network(*args, **kwargs):
        raise AssertionError("the archive was fetched from the network")

    monkeypatch.setattr(babyvision.urllib.request, "urlopen", no_network)
    return data


def _place(directory, data):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / babyvision.ARCHIVE).write_bytes(data)


def test_babyvision_tasks_are_registered_per_answer_kind():
    assert [n for n in T.names("vlm") if n.startswith("babyvision_")] == ["babyvision_choice", "babyvision_blank"]
    choice, blank = T.get("babyvision_choice"), T.get("babyvision_blank")
    assert (choice.kind, choice.default_limit) == ("multiple_choice_letter", 135)
    assert (blank.kind, blank.default_limit) == ("item_sequence", 253)
    assert choice.val_limit == blank.val_limit == 0


def test_babyvision_blank_rows(tmp_path, archive):
    _place(tmp_path / "babyvision_blank", archive)
    task = T.get("babyvision_blank")
    assert task.download(tmp_path / "babyvision_blank", limit=253, seed=1)["kept"] == 2
    rows = {r["id"]: r for r in T.load_rows(tmp_path / "babyvision_blank" / "manifest.json")}
    assert set(rows) == {"babyvision-1", "babyvision-2"}
    row = rows["babyvision-1"]
    assert row["prompt"] == "Which row and column?\n" + babyvision.BLANK_DIRECT
    assert row["answers"] == ["(4,7)"] and row["task"] == "item_sequence" and "choices" not in row
    assert row["metadata"] == {"category": "Fine-grained Discrimination", "subtype": "Find the different"}
    assert "reference solution" not in json.dumps(row)
    assert (tmp_path / "babyvision_blank" / "images" / "a.png").read_bytes() == b"pixels-1"
    assert not (tmp_path / "babyvision_blank" / "images" / "c.png").exists()        # the other subset's
    batch, _ = T.build_cases(task, tmp_path / "babyvision_blank" / "manifest.json")
    case = next(c for c in batch if c.id == "babyvision-2")
    assert T.score_case(case, "2-G, 1-C") and not T.score_case(case, "1-G, 2-C")
    assert T.answer_key(case, "2-G, 1-C") == "1-c,2-g"


def test_babyvision_choice_rows(tmp_path, archive):
    _place(tmp_path / "babyvision_choice", archive)
    task = T.get("babyvision_choice")
    assert task.download(tmp_path / "babyvision_choice", limit=1, seed=1)["kept"] == 1
    assert task.download(tmp_path / "babyvision_choice", limit=0, seed=1)["kept"] == 2
    rows = {r["id"]: r for r in T.load_rows(tmp_path / "babyvision_choice" / "manifest.json")}
    three, six = rows["babyvision-3"], rows["babyvision-4"]
    assert three["prompt"] == ("Which view?\nChoices:\n(A) Left one\n(B) Middle one\n(C) Right one\n"
                               "Reply with only the letter of the correct option (A, B or C), with no explanation.")
    assert six["prompt"].endswith("(A, B, C, D, E or F), with no explanation.")
    assert (three["answers"], three["choices"]) == (["C"], ["A", "B", "C"])
    assert (six["answers"], six["choices"]) == (["A"], list("ABCDEF"))               # index given as text
    assert three["metadata"]["options"] == ["Left one", "Middle one", "Right one"]
    batch, _ = T.build_cases(task, tmp_path / "babyvision_choice" / "manifest.json")
    case = next(c for c in batch if c.id == "babyvision-4")
    assert case.metadata["choices"] == list("ABCDEF")
    assert T.score_case(case, "A") and T.score_case(case, "(A)") and not T.score_case(case, "F")


def test_babyvision_takes_the_archive_from_the_task_beside_it(tmp_path, archive):
    _place(tmp_path / "babyvision_blank", archive)
    T.get("babyvision_choice").download(tmp_path / "babyvision_choice", limit=0, seed=1)   # no network (fixture)
    assert (tmp_path / "babyvision_choice" / babyvision.ARCHIVE).read_bytes() == archive


def test_babyvision_refuses_an_archive_that_is_not_the_pinned_one(tmp_path, archive):
    _place(tmp_path / "babyvision_blank", archive + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        T.get("babyvision_blank").download(tmp_path / "babyvision_blank", limit=0, seed=1)
    assert not (tmp_path / "babyvision_blank" / babyvision.ARCHIVE).exists()


def test_babyvision_fetches_the_pinned_commit(tmp_path, archive, monkeypatch):
    seen = []

    def fake_urlopen(request, timeout):
        seen.append(request.full_url)
        return io.BytesIO(archive)

    monkeypatch.setattr(babyvision.urllib.request, "urlopen", fake_urlopen)
    T.get("babyvision_blank").download(tmp_path / "babyvision_blank", limit=0, seed=1)
    assert seen == [babyvision.ARCHIVE_URL] and babyvision.COMMIT in babyvision.ARCHIVE_URL
