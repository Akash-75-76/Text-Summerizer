import pytest
from fastapi.testclient import TestClient

from app import app
from summarizer.text import clean, recase, split, units

client = TestClient(app)
CHAT = """Neha: Are we still going to Lonavala this weekend?
Arjun: Yes! I booked two rooms for Saturday night
Neha: Should we take the train?
Arjun: Yes, my car is at the garage"""
count = lambda t: len(t.split())


def test_cleaning_matches_training():
    assert clean("Hi  <file_gif>\r\nThere <b>YOU</b>") == "hi there you"


def test_chat_is_cut_between_messages():
    parts = split(CHAT, count, 14)
    assert len(parts) == 3 and all(p.startswith(("Neha:", "Arjun:")) for p in parts)
    assert " ".join(parts).split() == CHAT.split()


def test_text_without_full_stops_is_still_cut():
    parts = split("word " * 100, count, 30)
    assert all(count(p) <= 30 for p in parts) and sum(map(count, parts)) == 100


def test_sentences():
    assert units("One is here. Two is there! Three?") == ["One is here.", "Two is there!", "Three?"]


def test_names_get_capitals_back():
    assert recase("arjun and neha go to lonavala. they take the train", CHAT) == "Arjun and Neha go to Lonavala. They take the train."
    assert recase("i'm meeting arjun's team", CHAT) == "I'm meeting Arjun's team."


@pytest.mark.parametrize("length", ["short", "normal"])
def test_real_summary(length):
    r = client.post("/summarize/", json={"dialogue": CHAT, "length": length})
    s = r.json()
    assert r.status_code == 200 and 3 <= s["words_after"] < s["words_before"]
    assert "Lonavala" in s["summary"] or "Arjun" in s["summary"]


def test_old_requests_still_work():
    assert "summary" in client.post("/summarize/", json={"dialogue": CHAT}).json()


@pytest.mark.parametrize("bad", [{}, {"dialogue": ""}, {"dialogue": "x" * 12001}, {"dialogue": "hi there", "length": "huge"}])
def test_bad_requests(bad):
    assert client.post("/summarize/", json=bad).status_code == 422


def test_page():
    assert "ChatBrief" in client.get("/").text
