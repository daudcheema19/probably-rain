"""The radar network for the demo page: four images and how the rain moves in, chances over the city out.

CUDA_VISIBLE_DEVICES= .venv-gpu/bin/python -m probably_rain.export_radar
"""

import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from .download import DATA
from .learn import UNKNOWN, Net, city_box, slid
from .nowcast import CITY, LEADS, PAST
from .places import PLACES
from .radar import square

OUT = Path("demo/radar.onnx")


class Page(nn.Module):
    """learn.view and the network in one, for a single moment."""

    def __init__(self, net, usual):
        super().__init__()
        rows, cols, self.inner = city_box()
        self.net, self.box = net, (rows, cols)
        self.register_buffer("usual", usual[rows, cols][None, None].float())
        self.register_buffer("rows", torch.arange(rows.start, rows.stop))
        self.register_buffer("cols", torch.arange(cols.start, cols.stop))

    def forward(self, pics, flow):
        raw = pics[:, :, self.box[0], self.box[1]]
        past = torch.where(raw == UNKNOWN, 0, raw).float() / 255
        missing = (raw == UNKNOWN).float()  # same mask channel as learn.view
        x = torch.cat([past, missing, slid(pics[:, PAST - 1], flow, self.rows, self.cols), self.usual], 1)
        return torch.sigmoid(self.net(x))[0, :, self.inner[0], self.inner[1]]


def load():
    saved = torch.load(DATA / "nowcast.pt", map_location="cpu")
    net = Net()
    net.load_state_dict(saved["net"])
    return Page(net, saved["usual"]).eval()


def halve(model):
    """Weights as 16-bit floats, widened again when the page loads them."""
    casts, keep = [], []
    for t in model.graph.initializer:
        a = numpy_helper.to_array(t)
        if t.data_type == TensorProto.FLOAT and a.size > 1000:
            keep.append(numpy_helper.from_array(a.astype(np.float16), t.name + "_16"))
            casts.append(helper.make_node("Cast", [t.name + "_16"], [t.name], to=TensorProto.FLOAT))
        else:
            keep.append(t)
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return model


def main():
    page = load()
    pics, flow = torch.zeros(1, PAST, 400, 600, dtype=torch.int32), torch.zeros(1, 50, 75, 2)
    torch.onnx.export(page, (pics, flow), OUT, input_names=["pics", "flow"], output_names=["chances"], opset_version=18, dynamo=True, external_data=False)
    onnx.save(halve(onnx.load(OUT)), OUT)
    at = {p.key: [square(p.lat, p.lon)[0] - CITY[0].start, square(p.lat, p.lon)[1] - CITY[1].start] for p in PLACES}
    print(json.dumps({"leads": LEADS, "size": [CITY[0].stop - CITY[0].start, CITY[1].stop - CITY[1].start], "at": at}), OUT.stat().st_size)


if __name__ == "__main__":
    main()
