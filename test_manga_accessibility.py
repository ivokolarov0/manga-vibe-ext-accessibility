"""Tests with a fake Ollama. Run: python -m pytest (with MangaVibe's requirements installed)."""

import json
import shutil
import sys
import time
from pathlib import Path

import httpx
import pytest

from conftest import TMP

PID = "manga-accessibility"
PLUGINS_DIR = TMP / "data" / "plugins"

# what a model answers for a page: two panels, right to left
ANSWER = {
    "panels": [
        {
            "box": [500, 0, 1000, 500],
            "scene": "Haruka and a boy stand in the rain",
            "lines": [
                {
                    "original": "ねえ、聞いてる？",
                    "kind": "speech",
                    "speaker": "Haruka",
                    "text": "Hey, are you listening?",
                    "box": [700, 50, 900, 300],
                },
                {
                    "original": "ザーッ",
                    "kind": "sound",
                    "speaker": "the rain",
                    "text": "ZAAA (heavy rain)",
                    "box": [0, 0, 0, 0],
                },
            ],
        },
        {
            "box": [0, 0, 500, 500],
            "scene": "The boy looks away.",
            "lines": [{"original": "…", "kind": "thought", "speaker": "the boy", "text": "Not again", "box": None}],
        },
    ],
    "summary": "Haruka talks to a boy in the rain.",
    "characters": [
        {"name": "Haruka", "look": "girl with short black hair"},
        {"name": "the boy", "look": "boy in a cap"},
    ],
}


class FakeOllama:
    def __init__(self, answer=ANSWER, models=("gemma4:latest",), vision=True):
        self.answer, self.models, self.vision, self.asked = answer, models, vision, []

    def __call__(self, request: httpx.Request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.models]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"] + (["vision"] if self.vision else [])})
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        self.asked.append(body)
        assert body["messages"][0]["images"] and body["format"]["required"]
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(self.answer)}})


@pytest.fixture()
def plugin(client, monkeypatch):
    from app.plugins import manager

    dest = PLUGINS_DIR / "manga_accessibility.py"
    shutil.copy(Path(__file__).with_name("manga_accessibility.py"), dest)
    client.post("/api/plugins/reload")
    p = manager.get(PID)
    assert p is not None
    module = sys.modules[type(p).__module__]
    fake = FakeOllama()
    monkeypatch.setattr(module, "_http", lambda timeout: httpx.Client(transport=httpx.MockTransport(fake)))
    client.put(f"/api/plugins/{PID}/settings", json={"ollama_url": "pc:11434", "detail": ""})
    forget(p)
    yield p, module, fake
    client.post(f"/api/plugins/{PID}/actions/stop")
    forget(p)
    dest.unlink()
    client.post("/api/plugins/reload")


def forget(p):
    """Every saved description and character list: each test starts from nothing."""
    from app.db import SessionLocal
    from app.models import Series
    from app.plugins import Context

    with SessionLocal() as db:
        ctx = Context(p, db)
        ctx.clear_page_data()
        for (sid,) in db.query(Series.id):
            ctx.clear_series_data(sid)
        db.commit()


def first_book(client, folder="Series B"):
    """By folder name (other tests change titles), like MangaVibe's own overlay tests."""
    from app.db import SessionLocal
    from app.models import Series

    with SessionLocal() as db:
        sid = db.query(Series.id).filter_by(folder_name=folder).scalar()
    return client.get(f"/api/series/{sid}/books").json()[0]


def wait_ready(client, book_id, page, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        layer = client.get(f"/api/books/{book_id}/overlays/{page}").json()["layers"][0]
        if not layer["pending"]:
            return layer
        time.sleep(0.05)
    raise AssertionError("page never got ready")


def test_describes_a_page(client, plugin):
    p, module, fake = plugin
    book = first_book(client)
    layer = wait_ready(client, book["id"], 0)
    assert layer["message"] == ""
    assert layer["boxes"] == []  # nothing is drawn over the page
    if module.HAS_SPEECH:
        assert layer["speech"] == (
            "Page 1.\n"
            "Panel 1. Haruka and a boy stand in the rain.\n"
            "Haruka says: Hey, are you listening?\n"
            "Sound: ZAAA (heavy rain).\n"
            "Panel 2. The boy looks away.\n"
            "The boy thinks: Not again."
        )
    if module.HAS_NOTE:
        assert layer["note"] == "Haruka talks to a boy in the rain."
    # the page went to Ollama as a JPEG, with the language in the question
    image = fake.asked[0]["messages"][0]["images"][0]
    assert image.startswith("/9j/")  # base64 of a JPEG's first bytes
    assert "in English" in fake.asked[0]["messages"][0]["content"]
    # the model isn't asked where the bubbles are any more
    line_schema = fake.asked[0]["format"]["properties"]["panels"]["items"]["properties"]["lines"]["items"]
    assert "box" not in line_schema["properties"]


def test_characters_are_kept_per_series(client, plugin):
    p, module, fake = plugin
    if not hasattr(module, "HAS_NOTE") or not module.HAS_NOTE:
        pytest.skip("needs MangaVibe with plugin API 4")
    book = first_book(client)
    wait_ready(client, book["id"], 0)
    wait_ready(client, book["id"], 1)
    from app.db import SessionLocal
    from app.plugins import Context

    with SessionLocal() as db:
        chars = Context(p, db).get_series_data(book["series_id"], "characters")
    assert chars == [{"name": "Haruka", "look": "girl with short black hair"}]  # "the boy" is not a name
    # a later page is asked with the list, and with the page before
    later = [a["messages"][0]["content"] for a in fake.asked[1:]]
    assert any("- Haruka: girl with short black hair" in q for q in later)
    assert any("The page before: Haruka talks to a boy in the rain." in q for q in later)


def test_text_only(client, plugin):
    p, module, fake = plugin
    client.put(f"/api/plugins/{PID}/settings", json={"detail": "text"})
    book = first_book(client)
    layer = wait_ready(client, book["id"], 0)
    if module.HAS_SPEECH:
        assert layer["speech"] == (
            "Page 1.\nHaruka says: Hey, are you listening?\nSound: ZAAA (heavy rain).\nThe boy thinks: Not again."
        )


def test_badges_and_book_actions(client, plugin):
    p, module, fake = plugin
    book = first_book(client)
    r = client.post(f"/api/books/{book['id']}/actions/{PID}/chapter").json()
    end = time.time() + 15
    while time.time() < end and "Described" != (first_book(client)["badges"] or [{}])[0].get("text"):
        time.sleep(0.05)
    assert first_book(client)["badges"][0]["text"] == "Described", r
    assert len(fake.asked) == book["page_count"]
    # again: every page is asked again (none skipped because the worker still saw the old ones)
    client.post(f"/api/books/{book['id']}/actions/{PID}/again")
    end = time.time() + 15
    while time.time() < end and len(fake.asked) < 2 * book["page_count"]:
        time.sleep(0.05)
    time.sleep(0.3)
    assert len(fake.asked) == 2 * book["page_count"]
    assert first_book(client)["badges"][0]["text"] == "Described"


def test_a_bad_answer_is_saved_as_failed(client, plugin):
    p, module, fake = plugin
    fake.answer = "not a description"
    book = first_book(client)
    layer = wait_ready(client, book["id"], 0)
    assert layer["message"].startswith("Couldn't describe this page")
    if module.HAS_SPEECH:
        assert layer["speech"] == "Page 1. This page couldn't be described."


def test_without_a_server(client, plugin):
    client.put(f"/api/plugins/{PID}/settings", json={"ollama_url": ""})
    layer = client.get(f"/api/books/{first_book(client)['id']}/overlays/0").json()["layers"][0]
    assert not layer["pending"] and "set the Ollama server" in layer["message"]


def test_test_connection(client, plugin):
    p, module, fake = plugin
    assert client.post(f"/api/plugins/{PID}/actions/test").json()["message"] == "Connected: gemma4 is ready"
    fake.models = ("llama3:latest",)
    assert "ollama pull gemma4" in client.post(f"/api/plugins/{PID}/actions/test").json()["message"]
    fake.models, fake.vision = ("gemma4:latest",), False
    assert "can't see pictures" in client.post(f"/api/plugins/{PID}/actions/test").json()["message"]


def test_clean_and_speech_from_odd_answers():
    """The model's numbers and words, cleaned up without MangaVibe."""
    import importlib

    module = importlib.import_module("manga_accessibility")
    assert module._box([100, 200, 300, 400]) == [0.1, 0.2, 0.2, 0.2]
    assert module._box([0.1, 0.2, 0.3, 0.4]) == [0.1, 0.2, 0.2, 0.2]  # fractions
    assert module._box([300, 400, 100, 200]) == [0.1, 0.2, 0.2, 0.2]  # corners swapped
    assert module._box([0, 0, 0, 0]) is None and module._box("x") is None and module._box([1, 2]) is None
    data = module.clean(
        {"panels": [{"scene": "", "lines": [{"text": " Hi ", "kind": "shout", "speaker": ""}]}], "summary": "s"}
    )
    assert data["panels"][0]["lines"][0]["kind"] == "speech"
    assert module.speech_for(data, 4) == "Page 5.\nSpeech bubble: Hi."
    assert module.speech_for({"panels": []}, 0) == "Page 1.\nNothing to describe on this page."
    assert module._url("pc:11434/v1/") == "http://pc:11434"


def test_panels_in_reading_order():
    import importlib

    ma = importlib.import_module("manga_accessibility")
    p = lambda name, x, y, w, h: {"name": name, "box": [x, y, w, h]}
    # a row of two, then a tall panel on the right beside two small ones on the left
    page = [
        p("top-left", 0, 0, 0.5, 0.3),
        p("top-right", 0.5, 0, 0.5, 0.3),
        p("low-left-1", 0, 0.32, 0.5, 0.3),
        p("low-left-2", 0.01, 0.65, 0.48, 0.3),
        p("tall-right", 0.5, 0.32, 0.5, 0.65),
    ]
    names = lambda panels: [x["name"] for x in panels]
    assert names(ma.order_panels(page, "rtl")) == ["top-right", "top-left", "tall-right", "low-left-1", "low-left-2"]
    assert names(ma.order_panels(page, "ltr")) == ["top-left", "top-right", "low-left-1", "low-left-2", "tall-right"]
    assert names(ma.order_panels(page, "vertical"))[:2] == ["top-left", "top-right"]
    # a panel without a place: the model's order is kept
    assert ma.order_panels(page[:1] + [{"name": "x", "box": None}], "rtl")[1]["name"] == "x"


def test_the_same_speaker_is_named_once():
    import importlib

    ma = importlib.import_module("manga_accessibility")
    line = lambda who, text, kind="speech": {"kind": kind, "speaker": who, "text": text}
    data = {
        "panels": [
            {
                "scene": "Haruka waves.",
                "lines": [
                    line("Haruka", "Hi"),
                    line("Haruka", "Wait"),
                    line("Taro", "What?"),
                    line("Haruka", "Nothing"),
                ],
            },
            {"scene": "Haruka runs.", "lines": [line("Haruka", "Bye"), line("Haruka", "Hm", "thought")]},
        ]
    }
    assert ma.speech_for(data, 0) == (
        "Page 1.\nPanel 1. Haruka waves.\nHaruka says: Hi.\nWait.\nTaro says: What?\n"
        "Haruka says: Nothing.\nPanel 2. Haruka runs.\nHaruka says: Bye.\nHaruka thinks: Hm."
    )
    # only the text: no description in between, so the next panel goes on without the name
    assert ma.speech_for(data, 0, "text").split("\n")[4:6] == ["Haruka says: Nothing.", "Bye."]
    # only the pictures: what each panel shows, no text
    assert ma.speech_for(data, 0, "scene") == "Page 1.\nPanel 1. Haruka waves.\nPanel 2. Haruka runs."
    assert ma.speech_for({"panels": []}, 0, "scene") == "Page 1.\nNothing to describe on this page."
    # people without a name are never joined: two of them may be two people
    two = {"panels": [{"scene": "", "lines": [line("", "A"), line("", "B")]}]}
    assert ma.speech_for(two, 0, "text") == "Page 1.\nSpeech bubble: A.\nSpeech bubble: B."


def test_names_and_descriptions():
    import importlib

    ma = importlib.import_module("manga_accessibility")
    assert all(ma.is_name(n) for n in ("Haruka", "Bam-chan", "Okarun", "Mr. Turbo Granny"))
    assert not any(ma.is_name(n) for n in ("person on the left", "the boy", "Tall man", "unknown", "", "x" * 41))


def test_reading_order_from_the_series(client, plugin):
    """The panels are read the way the series reads: pages turn the same way for every paged series, so the
    panels go by where it's from (a manhwa left to right, a manga from Japan right to left); a webtoon (the
    reader's vertical mode) top to bottom."""
    p, module, fake = plugin
    book = first_book(client)
    sid = book["series_id"]

    def asked_again():
        client.post(f"/api/books/{book['id']}/actions/{PID}/again")
        wait_ready(client, book["id"], 0)
        return fake.asked[-1]["messages"][0]["content"]

    client.put(f"/api/series/{sid}/metadata", json={"country_of_origin": "KR"})
    try:
        wait_ready(client, book["id"], 0)
        assert "LEFT TO RIGHT" in fake.asked[0]["messages"][0]["content"]
        client.put(f"/api/series/{sid}/metadata", json={"country_of_origin": "JP"})
        assert "RIGHT TO LEFT" in asked_again()
        client.patch(f"/api/series/{sid}", json={"reader_mode": "vertical"})
        assert "TOP TO BOTTOM" in asked_again()
    finally:
        client.patch(f"/api/series/{sid}", json={"reader_mode": "default"})
        client.put(f"/api/series/{sid}/metadata", json={"country_of_origin": None, "unlock": ["country_of_origin"]})


def test_an_answer_that_never_ends_fails_the_page(client, plugin):
    p, module, fake = plugin

    def looping(request):  # a model repeating itself until the length limit: the JSON never closes
        fake(request)  # (records what was asked)
        return httpx.Response(
            200, json={"message": {"content": '{"panels": [{"scene": "a a a a'}, "done_reason": "length"}
        )

    module._http = lambda timeout: httpx.Client(transport=httpx.MockTransport(looping))
    book = first_book(client)
    layer = wait_ready(client, book["id"], 0)
    assert "went on too long" in layer["message"]
    temps = [a["options"]["temperature"] for a in fake.asked]
    assert temps[:2] == [0.2, 0.6] and fake.asked[0]["options"]["num_predict"] == module.MAX_TOKENS


def test_a_timeout_fails_the_page_instead_of_waiting_forever(client, plugin):
    """Ollama busy for too long (e.g. with another program) is a failed try, not "offline" forever."""
    p, module, fake = plugin

    def slow(request):
        raise httpx.ReadTimeout("no answer", request=request)

    module._http = lambda timeout: httpx.Client(transport=httpx.MockTransport(slow))
    book = first_book(client)
    layer = wait_ready(client, book["id"], 0)
    assert "didn't answer" in layer["message"]
    assert p.offline == ""


def test_signs_and_sounds_next_to_each_other_are_one_line():
    import importlib

    ma = importlib.import_module("manga_accessibility")
    sign = lambda t: {"kind": "sign", "speaker": "", "text": t}
    data = {
        "panels": [
            {
                "scene": "",
                "lines": [
                    sign("Oden"),
                    sign("Beef."),
                    sign("oden"),
                    sign("Udon"),
                    {"kind": "sound", "speaker": "", "text": "BAM"},
                    {"kind": "sound", "speaker": "", "text": "BAM"},
                ],
            }
        ]
    }
    assert ma.speech_for(data, 0, "text") == "Page 1.\nWritten: Oden, Beef, Udon.\nSound: BAM."


def test_text_in_a_corner_is_part_of_its_panel():
    """A small model gives text without a bubble (or a small face) as a panel of its own: it goes back
    into the panel it is drawn in."""
    import importlib

    ma = importlib.import_module("manga_accessibility")
    line = lambda text: {"kind": "speech", "speaker": "", "text": text, "original": ""}
    top = {"box": [0.0, 0.0, 1.0, 0.5], "scene": "A girl smiles.", "lines": [line("Alive!")]}
    corner = {"box": [0.8, 0.35, 0.15, 0.12], "scene": "A small worried face.", "lines": [line("Did we win?")]}
    bottom = {"box": [0.0, 0.5, 1.0, 0.5], "scene": "Two friends sit.", "lines": [line("We did.")]}
    out = ma.fix_panels([top, corner, bottom])
    assert [p["scene"] for p in out] == ["A girl smiles. A small worried face.", "Two friends sit."]
    assert [x["text"] for x in out[0]["lines"]] == ["Alive!", "Did we win?"]
    # only text, outside every frame (in the gutter): to the nearest panel
    gutter = {"box": [0.0, 0.48, 0.3, 0.03], "scene": "", "lines": [line("Later...")]}
    assert len(ma.fix_panels([top, gutter, bottom])) == 2
    # real panels stay as they are, and so does a panel without a place
    assert ma.fix_panels([top, bottom]) == [top, bottom]
    assert len(ma.fix_panels([top, {"box": None, "scene": "x", "lines": []}, bottom])) == 3


def drawn_page(panels, size=(800, 1200)):
    """A white page with a framed, busy picture (a dark grid on grey tone) at each (x1, y1, x2, y2)."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    for x1, y1, x2, y2 in panels:
        d.rectangle([x1, y1, x2, y2], fill=(150, 150, 150), outline="black", width=3)
        for x in range(x1 + 10, x2, 23):
            d.line([x, y1, x, y2], fill="black", width=2)
        for y in range(y1 + 7, y2, 31):
            d.line([x1, y, x2, y], fill="black", width=2)
    return im


def test_panels_are_found_in_the_picture():
    import importlib
    import io
    from PIL import Image, ImageDraw

    ma = importlib.import_module("manga_accessibility")
    # a wide panel on top, two side by side below; a white bubble across the gutter between those two
    im = drawn_page([(30, 30, 770, 500), (30, 530, 390, 1170), (410, 530, 770, 1170)])
    ImageDraw.Draw(im).ellipse([340, 700, 460, 820], fill="white", outline="black", width=3)
    found = sorted(ma.find_frames(im), key=lambda b: (b[1], b[0]))
    assert len(found) == 3
    assert [round(v, 2) for v in found[0]] == [0.04, 0.03, 0.93, 0.39]
    # in manga order the right one of the two comes first; they're numbered on the picture for the model
    out = io.BytesIO()
    im.save(out, "PNG")
    picture, frames = ma.prepare(out.getvalue(), "rtl")
    assert [round(f[0], 2) for f in frames] == [0.04, 0.51, 0.04]
    red = Image.open(io.BytesIO(picture)).convert("RGB").getpixel((40, 40))
    assert isinstance(red, tuple) and red[0] > 200  # the red number in panel 1
    # a page without gutters (one picture over all of it): nothing found, the model finds the panels
    _, frames = ma.prepare(_png(drawn_page([(0, 0, 800, 1200)])), "rtl")
    assert frames == []


def _png(im):
    import io

    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


def test_descriptions_go_to_the_panels_found():
    import importlib

    ma = importlib.import_module("manga_accessibility")
    frames = [[0.5, 0, 0.5, 0.5], [0, 0, 0.5, 0.5], [0, 0.5, 1, 0.5]]
    line = lambda text: {"kind": "speech", "speaker": "", "text": text, "original": ""}
    answer = [
        {"n": 1, "scene": "A girl.", "lines": [line("Hi")], "box": None},
        {"n": 1, "scene": "A small face in the corner.", "lines": [line("Hey")], "box": None},  # split off
        {"n": 3, "scene": "A street.", "lines": [], "box": None},  # 2 is empty
        {"n": 99, "scene": "", "lines": [line("Bye")], "box": None},
    ]  # no such
    out = ma.panels_for(answer, frames)
    assert [p["scene"] for p in out] == ["A girl. A small face in the corner.", "A street."]
    assert [[x["text"] for x in p["lines"]] for p in out] == [["Hi", "Hey"], ["Bye"]]
    assert out[1]["box"] == [0, 0.5, 1, 0.5] and "n" not in out[0]
    # the model is asked for the panels' numbers
    assert "panel" in ma.NUMBERED["properties"]["panels"]["items"]["required"]
    assert "outlined in red" in ma.describe_prompt("English", "", [], "", "rtl", 3)
    assert "outlined in red" not in ma.describe_prompt("English", "", [], "", "rtl", 0)


def test_nobody_is_named_in_a_panel_without_people():
    """A panel with only bubbles: the model would guess the speaker from the panel below. Where the
    bubble is, instead."""
    import importlib

    ma = importlib.import_module("manga_accessibility")
    data = ma.clean(
        {
            "panels": [
                {
                    "scene": "An empty street.",
                    "people_shown": False,
                    "lines": [
                        {"kind": "speech", "speaker": "Haruka", "place": "right", "text": "Wait"},
                        {"kind": "thought", "speaker": "Taro", "place": "middle", "text": "Hm"},
                        {"kind": "sound", "speaker": "", "place": "left", "text": "BANG"},
                    ],
                },
                {
                    "scene": "Haruka and Taro.",
                    "people_shown": True,
                    "lines": [
                        {"kind": "speech", "speaker": "Haruka", "place": "left", "text": "Here"},
                        {"kind": "speech", "speaker": "", "place": "nowhere", "text": "Who?"},
                    ],
                },
            ],
            "summary": "",
        }
    )
    assert ma.speech_for(data, 0) == (
        "Page 1.\nPanel 1. An empty street.\nSpeech bubble on the right: Wait.\n"
        "Thought bubble in the middle: Hm.\nSound: BANG.\n"
        "Panel 2. Haruka and Taro.\nHaruka says: Here.\nSpeech bubble: Who?"
    )
    # the model is asked for both
    panel = ma.SCHEMA["properties"]["panels"]["items"]
    assert "people_shown" in panel["required"] and "place" in panel["properties"]["lines"]["items"]["required"]
    assert "people_shown" in ma.NUMBERED["properties"]["panels"]["items"]["required"]


def test_text_without_a_bubble_is_nobody_speaking():
    """Text loose on the art (murmurs, inner thoughts, voices around): read as such, never with a speaker."""
    import importlib

    ma = importlib.import_module("manga_accessibility")
    data = ma.clean(
        {
            "panels": [
                {
                    "scene": "Haruka walks home.",
                    "people_shown": True,
                    "lines": [
                        {"kind": "free", "speaker": "Haruka", "place": "bottom", "text": "So tired"},
                        {"kind": "speech", "speaker": "Haruka", "place": "top", "text": "I'm home"},
                    ],
                }
            ],
            "summary": "",
        }
    )
    assert ma.speech_for(data, 0) == (
        "Page 1.\nHaruka walks home.\nText without a bubble: So tired.\nHaruka says: I'm home."
    )
    assert (
        "free"
        in ma.SCHEMA["properties"]["panels"]["items"]["properties"]["lines"]["items"]["properties"]["kind"]["enum"]
    )
    assert "Only text with no outline at all is free" in ma.describe_prompt("English", "", [], "")
