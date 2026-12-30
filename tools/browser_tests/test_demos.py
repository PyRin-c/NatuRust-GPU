"""Exercise the generated HTML offline in Chromium."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
CROWD_FRAMES = 90


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    with browser.new_context(offline=True, viewport={"width": 1000, "height": 720}) as context:
        page = context.new_page()
        errors, network = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        def record_request(request):
            if request.url.startswith(("http:", "https:")):
                network.append(request.url)

        page.on("request", record_request)
        page.on("websocket", lambda websocket: network.append(websocket.url))
        yield page
        assert not errors
        assert not network


def generate(tmp_path, demo, *args):
    output = tmp_path / f"{demo}.html"
    subprocess.run([sys.executable, str(ROOT / "tools" / f"{demo}.py"), "--adult", *args, "-o", str(output)],
                   cwd=ROOT, check=True, timeout=60)
    return output.as_uri()


def after_browser_frames(page):
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")


def test_crowd_can_play_stop_and_play_again(page, tmp_path):
    page.goto(generate(tmp_path, "crowd_demo", "--people", "8", "--frames", str(CROWD_FRAMES)))
    for side in ("python", "rust"):
        expect(page.locator(f"#{side}-frame")).to_have_text(f"1 / {CROWD_FRAMES}")
        assert page.locator(f"canvas#{side}").evaluate(
            "canvas => canvas.getContext('2d').getImageData(2, 2, 1, 1).data[3]") == 255

    play = page.get_by_role("button", name="Play")
    play.click()
    page.wait_for_function("""() => ['python', 'rust'].every(
        side => Number(document.getElementById(side + '-frame').textContent.split(' / ')[0]) > 1)""")
    page.get_by_role("button", name="Stop").click()
    frames = page.locator("#python-frame, #rust-frame")
    paused = frames.all_text_contents()
    assert paused != [f"{CROWD_FRAMES} / {CROWD_FRAMES}"] * 2
    after_browser_frames(page)
    assert frames.all_text_contents() == paused

    play.click()
    for side in ("python", "rust"):
        expect(page.locator(f"#{side}-frame")).to_have_text(f"{CROWD_FRAMES} / {CROWD_FRAMES}", timeout=15_000)


@pytest.mark.parametrize("people", [1, 20])
def test_mesh_can_play_stop_and_change_view(page, tmp_path, people):
    page.add_init_script("""(() => {
        window.meshDraws = 0;
        const draw = WebGLRenderingContext.prototype.drawElements;
        WebGLRenderingContext.prototype.drawElements = function (...args) {
            draw.apply(this, args);
            window.meshDraws++;
        };
    })()""")
    page.goto(generate(tmp_path, "mesh_viewer", "--people", str(people)))
    status = page.locator("#status")
    expect(status).to_have_text(re.compile(rf"^{people} (person|people) · frame \d+/24"))
    page.wait_for_function("() => window.meshDraws > 0")

    canvas = page.locator("#view")
    page.get_by_role("button", name="Stop").click()
    after_browser_frames(page)
    paused = status.inner_text().split(" · ")[1]
    draws = page.evaluate("window.meshDraws")
    after_browser_frames(page)
    assert paused in status.inner_text()
    assert page.evaluate("window.meshDraws") == draws
    reset = page.get_by_role("button", name="Reset view")
    reset.click()
    after_browser_frames(page)
    assert page.evaluate("window.meshDraws") == draws

    initial_view = canvas.screenshot()
    box = canvas.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 70, y + 40)
    page.mouse.up()
    page.wait_for_function("draws => window.meshDraws > draws", arg=draws)
    dragged_view = canvas.screenshot()
    assert dragged_view != initial_view
    assert paused in status.inner_text()

    draws = page.evaluate("window.meshDraws")
    reset.click()
    page.wait_for_function("draws => window.meshDraws > draws", arg=draws)
    reset_view = canvas.screenshot()
    one_draw = page.evaluate("window.meshDraws") - draws
    assert reset_view != dragged_view
    assert paused in status.inner_text()

    draws = page.evaluate("window.meshDraws")
    width = canvas.evaluate("canvas => canvas.width")
    page.set_viewport_size({"width": 820, "height": 620})
    page.wait_for_function("draws => window.meshDraws > draws", arg=draws)
    assert canvas.evaluate("canvas => canvas.width") != width
    assert paused in status.inner_text()

    play = page.get_by_role("button", name="Play")
    play.click()
    play.click()
    expect(status).not_to_contain_text(paused)
    draws_per_frame = page.evaluate("""() => new Promise(done => requestAnimationFrame(() => {
        const before = window.meshDraws;
        requestAnimationFrame(() => done(window.meshDraws - before));
    }))""")
    assert draws_per_frame == one_draw
    assert canvas.evaluate("canvas => canvas.getContext('webgl').getError()") == 0
