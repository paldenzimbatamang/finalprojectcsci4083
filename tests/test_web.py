"""
Tests for web.py, the browser version of the pipeline.

Uses Flask's test client in mock mode: no browser, no API calls, free.
Production runs in the same thread during tests, so results are ready
as soon as the request returns.

Run with:  pytest tests/test_web.py
"""

import base64

import pytest

import config
import orchestrator
import web

TRIP = "Mobile, AL -> Biloxi, MS"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MOCK_MODE", True)
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(web, "RUNS", {})
    monkeypatch.delenv("SITE_PASSWORD", raising=False)  # your own .env may set them
    monkeypatch.delenv("PORT", raising=False)
    web.app.config["TESTING"] = True
    return web.app.test_client()


def start_trip(client, trip=TRIP) -> str:
    """Submit the trip form and return the review page URL."""
    response = client.post("/plan", data={"trip": trip})
    assert response.status_code == 302
    return response.headers["Location"]


def review_form(client, review_url, **changes) -> dict:
    """Read the review page's current values and apply changes, like a person editing."""
    run_id = review_url.split("/")[2]
    plan = web.load_plan(run_id)
    form = {"description": plan.description}
    for n, stop in enumerate(plan.stops, start=1):
        form[f"stop{n}_name"] = stop.name
        form[f"stop{n}_attractions"] = ", ".join(stop.attractions)
        form[f"stop{n}_video_prompt"] = stop.video_prompt
        form[f"stop{n}_narration"] = stop.narration
    form.update(changes)
    return form


def test_home_page_shows_trip_form_and_mock_banner(client):
    page = client.get("/").get_data(as_text=True)

    assert '<form method="post" action="/plan"' in page
    assert "Mock mode" in page


def test_empty_trip_shows_error_and_makes_no_run(client):
    page = client.post("/plan", data={"trip": "  "}).get_data(as_text=True)

    assert "Please type a trip" in page
    assert web.RUNS == {}


def test_full_flow_plan_review_approve_and_watch_results(client):
    review_url = start_trip(client)
    review_page = client.get(review_url).get_data(as_text=True)
    assert "Biloxi, MS" in review_page

    form = review_form(client, review_url, stop2_narration="Hello from the Biloxi lighthouse.")
    response = client.post(review_url, data={**form, "action": "approve"})
    run_url = response.headers["Location"]

    run_page = client.get(run_url).get_data(as_text=True)
    assert "<video" in run_page and "preview_silent.mp4" in run_page
    run_id = run_url.rsplit("/", 1)[1]
    assert web.load_plan(run_id).stops[1].narration == "Hello from the Biloxi lighthouse."  # edit was used
    video = client.get(f"{run_url}/files/preview_silent.mp4")
    assert video.status_code == 200 and video.mimetype == "video/mp4"


def make_video(client, trip=TRIP) -> str:
    """Plan, approve, and wait for the video. Returns the run page URL."""
    review_url = start_trip(client, trip)
    response = client.post(review_url, data={**review_form(client, review_url), "action": "approve"})
    return response.headers["Location"]


def test_run_page_plays_the_cloudinary_copy(client, monkeypatch):
    monkeypatch.setattr(orchestrator, "upload_video", lambda path, name: "https://res.cloudinary.com/x.mp4")

    run_page = client.get(make_video(client)).get_data(as_text=True)

    assert 'src="https://res.cloudinary.com/x.mp4"' in run_page
    assert 'href="https://res.cloudinary.com/x.mp4"' in run_page


def test_home_and_videos_page_show_every_rendered_video(client):
    assert "Videos you make will appear here" in client.get("/").get_data(as_text=True)
    run_url = make_video(client)

    for page in (client.get("/"), client.get("/videos")):
        html = page.get_data(as_text=True)
        assert f'href="{run_url}"' in html and "Biloxi" in html
        assert "preview_with_voiceover.mp4" in html


def test_rendered_videos_are_still_served_after_a_server_restart(client, monkeypatch):
    run_url = make_video(client)
    monkeypatch.setattr(web, "RUNS", {})  # a restarted server remembers nothing

    assert "<video" in client.get(run_url).get_data(as_text=True)
    assert client.get(f"{run_url}/files/preview_with_voiceover.mp4").status_code == 200
    assert f'href="{run_url}"' in client.get("/videos").get_data(as_text=True)


def test_regenerate_uses_reviewer_feedback(client):
    review_url = start_trip(client)

    client.post(review_url, data={**review_form(client, review_url), "action": "regenerate",
                                  "feedback": "more sunsets"})

    page = client.get(review_url).get_data(as_text=True)
    assert "more sunsets" in page


def test_approve_with_missing_narration_shows_problem_and_makes_nothing(client):
    review_url = start_trip(client)

    page = client.post(review_url, data={**review_form(client, review_url, stop1_narration=" "),
                                         "action": "approve"}).get_data(as_text=True)

    assert "has no narration" in page
    run_id = review_url.split("/")[2]
    assert not any((config.OUTPUT_DIR / run_id / "clips").iterdir())


def test_quit_stops_the_run(client):
    review_url = start_trip(client)

    response = client.post(review_url, data={**review_form(client, review_url), "action": "quit"})

    assert "Stopped at review" in client.get(response.headers["Location"]).get_data(as_text=True)


def test_unknown_run_and_unlisted_files_are_not_served(client):
    review_url = start_trip(client)
    run_url = review_url.rsplit("/", 1)[0]

    assert client.get("/runs/not-a-run/review").status_code == 404
    assert client.get(f"{run_url}/files/plan.json").status_code == 404
    assert client.get(f"{run_url}/files/..%2F..%2F.env").status_code == 404


def test_post_from_another_website_is_refused(client):
    response = client.post("/plan", data={"trip": TRIP}, headers={"Origin": "https://evil.example"})

    assert response.status_code == 403
    assert web.RUNS == {}


def login(password: str) -> dict:
    """The header a browser sends after you type the password (any username works)."""
    token = base64.b64encode(f"guest:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def test_online_site_without_a_password_refuses_every_page(client, monkeypatch):
    monkeypatch.setenv("PORT", "8080")  # Railway sets PORT, so the site is on the internet

    assert client.get("/").status_code == 503
    assert client.post("/plan", data={"trip": TRIP}).status_code == 503
    assert web.RUNS == {}


def test_site_password_is_required_when_set(client, monkeypatch):
    monkeypatch.setenv("SITE_PASSWORD", "tahoe-2026")

    no_password = client.get("/")
    assert no_password.status_code == 401
    assert no_password.headers["WWW-Authenticate"].startswith("Basic")
    assert client.get("/", headers=login("wrong")).status_code == 401
    assert client.post("/plan", data={"trip": TRIP}, headers=login("wrong")).status_code == 401
    assert web.RUNS == {}
    assert client.get("/", headers=login("tahoe-2026")).status_code == 200


def test_demo_runs_are_copied_into_the_gallery_once(client, monkeypatch, tmp_path):
    demo = tmp_path / "demo_runs" / "2026-01-02_030405"
    demo.mkdir(parents=True)
    (demo / "plan.json").write_text("demo plan")
    monkeypatch.setattr(web, "DEMO_RUNS_DIR", demo.parent)
    kept = config.OUTPUT_DIR / "2026-01-02_030405"

    web.copy_demo_runs()
    assert (kept / "plan.json").read_text() == "demo plan"

    (kept / "plan.json").write_text("changed on the server")
    web.copy_demo_runs()  # a later restart leaves runs already in output/ alone
    assert (kept / "plan.json").read_text() == "changed on the server"
