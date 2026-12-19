"""Tests for the Task 3 forecaster: encoding, windows, training and prediction records."""
# pylint: disable=missing-function-docstring

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cdc.data.release import Box, Chunk, Frame, load_release
from cdc.forecast.windows import chunk_boxes, windows

torch = pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from cdc.forecast.augment import corrupt, flip_x  # noqa: E402
from cdc.forecast.data import FishWindows, nearest_in_frame  # noqa: E402
from cdc.forecast.evaluate import Ensemble, errors  # noqa: E402
from cdc.forecast.model import (  # noqa: E402
    Forecaster,
    center_size,
    const_vel,
    decode_centers,
    encode,
)
from cdc.forecast.predict import chunk_records, load, predict_grid  # noqa: E402
from cdc.forecast.train import (  # noqa: E402
    load_chunks,
    load_windows,
    loss_fn,
    parse_root,
    split_chunks,
)

DEMO = Path("data/demo_001/participants")
TOOLS = Path("data/fish-tracking-coco-tools")

demo = pytest.mark.skipif(
    not DEMO.is_dir(), reason="run scripts/build_synthetic.sh to build the synthetic example"
)


def _chunk(n_frames, track_ids=(7, 3), interpolated=()):
    """Chunk whose fish i moves by (i + 1, 2 * (i + 1)) pixels per frame."""
    frames = [
        Frame(
            j + 1,
            Path(f"{j + 1}.jpg"),
            j,
            1280,
            720,
            [
                Box(t, 100 + j * (i + 1), 50 + 2 * j * (i + 1), 40, 20, j in interpolated)
                for i, t in enumerate(track_ids)
            ],
        )
        for j in range(n_frames)
    ]
    return Chunk("0101", "rec", 1, 1, "train", "w", list(track_ids), frames)


def test_encode_decode_round_trip():
    g = torch.Generator().manual_seed(0)
    boxes = torch.rand(5, 10, 4, generator=g) * 200 + 5
    ref = boxes[:, -1]
    back = decode_centers(encode(boxes, ref), ref)
    torch.testing.assert_close(back, center_size(boxes)[..., :2])


def test_untrained_model_is_constant_velocity():
    past = torch.as_tensor(chunk_boxes(_chunk(10))[:, :10], dtype=torch.float32)
    cv = decode_centers(const_vel(encode(past, past[:, -1])), past[:, -1])
    torch.testing.assert_close(Forecaster().predict(past), cv)
    # straight-line motion: constant velocity continues it exactly
    torch.testing.assert_close(cv[1, 0], torch.tensor([120.0 + 2 * 10, 60.0 + 4 * 10]))


def test_old_checkpoints_load_and_removed_heads_are_refused(tmp_path):
    state = Forecaster().state_dict()
    drop = ("nb_", "neighbours", "arch", "cv_k")
    old = {k: v for k, v in state.items() if not k.startswith(drop)}
    torch.save(
        old | {"basis": torch.zeros(0, 20), "heading": torch.tensor(0.0)}, tmp_path / "old.pt"
    )
    assert load(tmp_path / "old.pt").neighbours.item() == 0
    assert load(tmp_path / "old.pt").cv_k.item() == 3
    torch.save(state | {"heading": torch.tensor(1.0)}, tmp_path / "heading.pt")
    torch.save(state | {"basis": torch.zeros(4, 20)}, tmp_path / "pca.pt")
    for name in ("heading", "pca"):
        with pytest.raises(ValueError, match="removed"):
            load(tmp_path / f"{name}.pt")


def test_model_size_is_saved_and_reloaded(tmp_path):
    torch.manual_seed(0)
    model = Forecaster(d=64, heads=2, layers=3)
    nn_init = [p for n, p in model.named_parameters() if n.startswith("head.")]
    for p in nn_init:
        torch.nn.init.normal_(p, std=0.1)
    torch.save(model.state_dict(), tmp_path / "m.pt")
    back = load(tmp_path / "m.pt")
    assert back.arch.tolist() == [64, 2, 3] and len(back.body.layers) == 3
    past = torch.rand(4, 10, 4) * 100 + 20
    torch.testing.assert_close(back.predict(past), model.predict(past))


def _three_fish_chunk(n_frames=30):
    """Chunk with fish 1 and 2 near each other and fish 3 far away, all moving right."""
    frames = [
        Frame(
            j + 1,
            Path(f"{j + 1}.jpg"),
            j,
            1280,
            720,
            [
                Box(1, 100 + j, 100, 20, 10, False),
                Box(2, 130 + j, 105, 20, 10, False),
                Box(3, 900 + j, 600, 20, 10, False),
            ],
        )
        for j in range(n_frames)
    ]
    return Chunk("0101", "rec", 1, 1, "train", "w", [1, 2, 3], frames)


def test_window_neighbours_are_the_nearest_other_fish_and_match_prediction_time():
    chunk = _three_fish_chunk()
    data = FishWindows([chunk])
    per_fish = len(data) // 3
    rows = torch.tensor([0, per_fish + 4, 2 * per_fish + 7])  # fish 1, 2 and 3 windows
    nb, mask = data.neighbours(rows, 3)
    boxes = torch.as_tensor(chunk_boxes(chunk), dtype=torch.float32)
    torch.testing.assert_close(nb[0, 0], boxes[1, 0:10])  # fish 1 -> fish 2 first
    torch.testing.assert_close(nb[1, 0], boxes[0, 4:14])  # fish 2 -> fish 1 first
    torch.testing.assert_close(nb[2, 0], boxes[1, 7:17])  # fish 3 -> fish 2 (nearer than 1)
    assert mask.tolist() == [[True, True, False]] * 3
    grid = torch.stack([boxes[:, k : k + 10] for k in range(per_fish)])  # (windows, fish, 10, 4)
    nb2, mask2 = nearest_in_frame(grid, 3)
    torch.testing.assert_close(nb2.view(per_fish, 3, 3, 10, 4)[4, 1], nb[1])
    assert mask2.tolist() == [[True, True, False]] * (3 * per_fish)


def test_untrained_neighbour_model_is_constant_velocity_and_reloads(tmp_path):
    boxes = torch.as_tensor(chunk_boxes(_three_fish_chunk()), dtype=torch.float32)
    grid = torch.stack([boxes[:, k : k + 10] for k in range(5)])
    model = Forecaster()
    model.neighbours.fill_(2)
    past = grid.flatten(0, 1)
    cv = decode_centers(const_vel(encode(past, past[:, -1])), past[:, -1])
    torch.testing.assert_close(predict_grid(model, grid).flatten(0, 1), cv)
    torch.save(model.state_dict(), tmp_path / "nb.pt")
    assert load(tmp_path / "nb.pt").neighbours.item() == 2


def test_flip_mirrors_neighbours_with_their_fish():
    g = torch.Generator().manual_seed(0)
    past, fut = torch.rand(4, 10, 4, generator=g), torch.rand(4, 10, 4, generator=g)
    nb = torch.rand(4, 3, 10, 4, generator=g)
    p1, _, n1 = flip_x(past, fut, 1.0, torch.Generator().manual_seed(1), nb)
    torch.testing.assert_close(p1[..., 0], -past[..., 0] - past[..., 2])
    torch.testing.assert_close(n1[..., 0], -nb[..., 0] - nb[..., 2])


def test_neighbours_let_the_model_learn_a_turn_it_cannot_see_alone():
    torch.manual_seed(0)
    data = FishWindows([_three_fish_chunk(40)])
    rows = torch.arange(len(data))
    past, fut, real = data.batch(rows)
    nb, mask = data.neighbours(rows, 2)
    # each fish turns toward its nearest neighbour's side: same history, different future
    side = torch.sign(nb[:, 0, -1, 1] - past[:, -1, 1])[:, None]
    fut = fut.clone()
    fut[..., 1] += side * torch.arange(1, 11, dtype=fut.dtype) ** 2 * 0.3

    def trained(use_nb):
        model = Forecaster(d=32, heads=2, layers=1)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
        batch = (past, fut, real, nb, mask) if use_nb else (past, fut, real)
        for _ in range(300):
            loss = loss_fn(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return loss.item()

    assert trained(True) < 0.5 * trained(False)


def test_euclidean_loss_learns_curves():
    torch.manual_seed(0)
    data = FishWindows([_chunk(60)])
    model = Forecaster(d=32, heads=2, layers=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    past, fut, real = data.batch(torch.arange(len(data)))
    fut = fut.clone()
    fut[..., 1] += torch.arange(1, 11, dtype=fut.dtype) ** 2 * 0.5
    first = loss_fn(model, (past, fut, real), euclid=True).item()
    for _ in range(100):
        loss = loss_fn(model, (past, fut, real), euclid=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_windows_match_boxes_and_mask_interpolated_frames():
    chunk = _chunk(25, interpolated={15})
    data = FishWindows([chunk])
    assert len(data) == 2 * 6
    past, fut, real = data.batch(torch.arange(len(data)))
    boxes = chunk_boxes(chunk)
    np.testing.assert_allclose(past[6].numpy(), boxes[1, 0:10])  # fish 3, first window
    np.testing.assert_allclose(fut[2].numpy(), boxes[0, 12:22])  # fish 7, third window
    # frame index 15 is in the future part of all 6 windows of both fish
    assert (~real).sum().item() == 12
    assert not real[0, 15 - 10].item()


def test_no_windows_raises():
    with pytest.raises(ValueError):
        FishWindows([_chunk(19)])


def test_training_lowers_loss():
    torch.manual_seed(0)
    data = FishWindows([_chunk(60)])
    model = Forecaster(d=32, heads=2, layers=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = data.batch(torch.arange(len(data)))
    # turn the straight lines into curves so constant velocity is not already perfect
    past, fut, real = batch
    fut = fut.clone()
    fut[..., 1] += torch.arange(1, 11, dtype=fut.dtype) ** 2 * 0.5
    first = loss_fn(model, (past, fut, real)).item()
    for _ in range(100):
        loss = loss_fn(model, (past, fut, real))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_records_by_hand():
    chunk = _chunk(22)
    records = chunk_records(Forecaster(), chunk, "cpu")
    assert len(records) == 3
    r = records[1]
    assert set(r) == {
        "chunk_id",
        "observed_frames",
        "future_frames",
        "track_ids",
        "predicted_centers",
    }
    assert r["observed_frames"] == list(range(2, 12))
    assert r["future_frames"] == list(range(12, 22))
    assert r["track_ids"] == [7, 3]
    assert np.asarray(r["predicted_centers"]).shape == (2, 10, 2)


@demo
def test_release_without_images_keeps_boxes():
    full = load_release(DEMO)
    light = load_release(DEMO, images=False)
    assert [c.chunk_id for c in full] == [c.chunk_id for c in light]
    for a, b in zip(full, light, strict=True):
        np.testing.assert_allclose(chunk_boxes(a), chunk_boxes(b))
        assert b.frames[0].width == 0
        assert not any(box.interpolated for f in b.frames for box in f.boxes)


@demo
def test_load_windows_accepts_shards_with_the_same_chunk_ids():
    one = load_windows([DEMO], "validate", "cpu")
    two = load_windows([DEMO, DEMO], "validate", "cpu")
    assert len(two) == 2 * len(one) > 0


@demo
def test_root_suffix_keeps_or_drops_chunks():
    ids = [c.chunk_id for c in load_release(DEMO, "validate", images=False)]
    one = load_windows([f"{DEMO}@{ids[0]}"], "validate", "cpu")
    rest = load_windows([f"{DEMO}@-{ids[0]}"], "validate", "cpu") if len(ids) > 1 else []
    assert len(one) > 0 and len(one) + len(rest) == len(load_windows([DEMO], "validate", "cpu"))
    with pytest.raises(ValueError, match="no chunks"):
        load_windows([f"{DEMO}@nope"], "validate", "cpu")


def test_parse_root_reads_an_optional_split():
    assert parse_root("r") == ("r", None, set(), True)
    assert parse_root("r@-1,2") == ("r", None, {"1", "2"}, False)
    assert parse_root("r@validate:1,2") == ("r", "validate", {"1", "2"}, True)
    assert parse_root("r@validate:-1") == ("r", "validate", {"1"}, False)
    assert parse_root("r@validate:") == ("r", "validate", set(), True)
    with pytest.raises(ValueError, match="bad split"):
        parse_root("r@0102:1")


@demo
def test_root_split_adds_chunks_of_another_split():
    ids = [c.chunk_id for c in load_release(DEMO, "validate", images=False)]
    train = load_chunks([DEMO], "train")
    both = load_chunks([DEMO, f"{DEMO}@validate:{ids[0]}"], "train")
    assert len(both) == len(train) + 1
    assert both[-1].split == "validate" and both[-1].chunk_id == ids[0]
    rest = load_chunks([f"{DEMO}@validate:-{ids[0]}", DEMO], "train")
    assert len(rest) == len(ids) - 1 + len(train)
    assert ids[0] not in {c.chunk_id for c in rest if c.split == "validate"}


@demo
@pytest.mark.skipif(not TOOLS.is_dir(), reason="organizer helper repo not cloned")
def test_records_follow_the_organizer_windows():
    sys.path.insert(0, str(TOOLS))
    # pylint: disable=import-outside-toplevel,import-error
    from prediction_loader import PredictionDataset

    chunks = load_release(DEMO, "validate", images=False)
    records = [r for c in chunks for r in chunk_records(Forecaster(), c, "cpu")]
    assert len(records) == len(windows(chunks)) > 0
    dataset = PredictionDataset(str(DEMO), "validate")
    assert len(records) == len(dataset)
    for i, r in enumerate(records):
        assert dict(dataset.window_metadata(i), track_ids=dataset[i]["track_ids"]) == {
            k: r[k] for k in ("chunk_id", "observed_frames", "future_frames", "track_ids")
        }


def _curved_windows():
    data = FishWindows([_chunk(60)])
    past, fut, real = data.batch(torch.arange(len(data)))
    fut = fut.clone()
    fut[..., 1] += torch.arange(1, 11, dtype=fut.dtype) ** 2 * 0.5
    return data, past, fut, real


def test_split_chunks_is_fixed_nested_and_disjoint():
    chunks = [_chunk(20) for _ in range(20)]
    quarter, held = split_chunks(chunks, 0.2, 0.25)
    full, held_again = split_chunks(chunks, 0.2, 1.0)
    ids = {id(c) for c in full}
    assert len(held) == 4 and len(full) == 16 and len(quarter) == 4
    assert [id(c) for c in held] == [id(c) for c in held_again]
    assert {id(c) for c in quarter} <= ids and not ids & {id(c) for c in held}


def test_split_chunks_holds_out_only_chunks_with_windows():
    chunks = [_chunk(15) for _ in range(8)] + [_chunk(30) for _ in range(2)]
    keep, held = split_chunks(chunks, 0.2, 1.0)
    assert len(held) == 1 and held[0].n_windows == 11
    assert sum(c.n_windows for c in keep) == 11


def test_errors_of_untrained_model_equal_constant_velocity():
    data, _, _, _ = _curved_windows()
    out = errors(Forecaster(d=32, heads=2, layers=1), data)
    for k in ("ade", "fde", "fde_med", "fde_p90", "fde_bl"):
        assert out[k] == pytest.approx(out[f"cv_{k}"])
    # straight lines: constant velocity is exact
    assert out["fde"] == pytest.approx(0.0, abs=1e-3)
    assert out["n"] == len(data)


@demo
def test_training_mixes_batches_and_saves_the_last_step(tmp_path):
    out = tmp_path / "run"
    args = [sys.executable, "-m", "cdc.forecast.train", str(DEMO), "--out", str(out)]
    args += ["--steps", "2", "--batch", "8", "--eval-every", "1", "--mix-roots", str(DEMO)]
    args += ["--mix-share", "0.25", "--monitor-roots", str(DEMO)]
    run = subprocess.run(args, capture_output=True, text=True, check=True)
    assert "2 of 8 per batch" in run.stdout and "monitor FDE" in run.stdout
    assert (out / "best.pt").is_file() and (out / "last.pt").is_file()


@demo
def test_training_mixes_two_sources_at_their_own_shares(tmp_path):
    args = [sys.executable, "-m", "cdc.forecast.train", str(DEMO), "--out", str(tmp_path)]
    args += ["--steps", "1", "--batch", "20", "--mix", "0.05", str(DEMO)]
    args += ["--mix", "0.25", str(DEMO), str(DEMO)]
    run = subprocess.run(args, capture_output=True, text=True, check=True)
    assert "1 of 20 per batch" in run.stdout and "5 of 20 per batch" in run.stdout


def test_errors_report_hard_slice_and_noisy_inputs():
    data, _, _, _ = _curved_windows()
    out = errors(Forecaster(d=32, heads=2, layers=1), data)
    for k in ("hard_fde", "cv_hard_fde", "noisy_fde", "noisy_cv_fde", "noisy_fde_p90"):
        assert k in out
    assert out["hard_fde"] == pytest.approx(out["cv_hard_fde"])
    assert out["noisy_fde"] == pytest.approx(out["noisy_cv_fde"])


def test_noisy_inputs_are_drawn_on_cpu_so_every_device_scores_the_same():
    chunk = _chunk(60)
    data = FishWindows([chunk])
    past, fut, _ = data.batch(torch.arange(len(data)))
    noisy = corrupt(past, 1.0, torch.Generator().manual_seed(0))
    want = decode_centers(const_vel(encode(noisy, noisy[:, -1])), noisy[:, -1])
    true = center_size(fut)[..., :2]
    out = errors(Forecaster(d=32, heads=2, layers=1), data)
    assert out["noisy_cv_ade"] == pytest.approx((want - true).norm(dim=-1).mean().item())
    if torch.cuda.is_available():
        gpu = errors(Forecaster(d=32, heads=2, layers=1).cuda(), FishWindows([chunk], "cuda"))
        assert gpu["noisy_cv_ade"] == pytest.approx(out["noisy_cv_ade"], rel=1e-5)


@demo
def test_training_with_flip_corrupt_and_hard_sampling(tmp_path):
    out = tmp_path / "run"
    args = [sys.executable, "-m", "cdc.forecast.train", str(DEMO), "--out", str(out)]
    args += ["--steps", "2", "--batch", "8", "--eval-every", "1", "--flip", "0.5"]
    args += ["--corrupt", "0.5", "--hard-top", "0.2"]
    subprocess.run(args, capture_output=True, text=True, check=True)
    assert (out / "last.pt").is_file()


def test_ensemble_averages_members_and_gives_each_its_own_neighbours():
    torch.manual_seed(0)
    data = FishWindows([_three_fish_chunk()])
    plain, near = Forecaster(), Forecaster()
    near.neighbours.fill_(1)
    for m in (plain, near):
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.05)
    ens = Ensemble([plain, near])
    assert ens.neighbours == 1
    rows = torch.arange(len(data))
    past, _, _, nb, mask = data.batch(rows) + data.neighbours(rows, 2)
    want = (plain.predict(past) + near.predict(past, nb[:, :1], mask[:, :1])) / 2
    torch.testing.assert_close(ens.predict(past, nb, mask), want)
    assert errors(ens, data)["n"] == len(data)


def test_base_velocity_steps_set_the_untrained_guess_and_reload(tmp_path):
    torch.manual_seed(0)
    past = torch.rand(4, 10, 4) * 100 + 20
    for k in (1, 9):
        model = Forecaster(d=32, heads=2, layers=1, cv_k=k)
        want = decode_centers(const_vel(encode(past, past[:, -1]), k), past[:, -1])
        torch.testing.assert_close(model.predict(past), want)
        torch.save(model.state_dict(), tmp_path / f"k{k}.pt")
        back = load(tmp_path / f"k{k}.pt")
        assert back.cv_k.item() == k
        torch.testing.assert_close(back.predict(past), want)


def test_ensemble_records_average_the_members(tmp_path):
    torch.manual_seed(0)
    chunk = _three_fish_chunk()
    plain, near = Forecaster(), Forecaster()
    near.neighbours.fill_(2)
    for m in (plain, near):
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.05)
    for name, m in (("plain", plain), ("near", near)):
        torch.save(m.state_dict(), tmp_path / f"{name}.pt")
    ens = Ensemble([load(tmp_path / "plain.pt"), load(tmp_path / "near.pt")])
    got = chunk_records(ens, chunk, "cpu")
    each = [chunk_records(m, chunk, "cpu") for m in (plain, near)]
    assert len(got) == len(each[0]) == 30 - 19
    for r, a, b in zip(got, *each, strict=True):
        want = (np.array(a["predicted_centers"]) + np.array(b["predicted_centers"])) / 2
        np.testing.assert_allclose(r["predicted_centers"], want, rtol=1e-5, atol=1e-4)
