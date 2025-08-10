import base64
from io import BytesIO

import matplotlib
matplotlib.use('Agg')  # non-interactive backend for server
import seaborn as sns
sns.set_theme(style="white")  # apply seaborn white theme globally

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from flask import Flask, request, render_template, jsonify

import torch
from train import MnistModel
import config

# Device and model placeholder
MODEL = None
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

app = Flask(__name__)


class SaveOutput:
    """Callable hook container that saves module outputs."""
    def __init__(self):
        self.outputs = []

    def __call__(self, module, module_in, module_out):
        self.outputs.append(module_out)

    def clear(self):
        self.outputs = []


def register_hook():
    """
    Register forward hooks on Conv2d layers.
    Returns (save_output, handles) where handles is a list of hook handles that must be removed later.
    """
    save_output = SaveOutput()
    handles = []
    for layer in MODEL.modules():
        if isinstance(layer, torch.nn.Conv2d):
            handle = layer.register_forward_hook(save_output)
            handles.append(handle)
    return save_output, handles


def remove_hooks(handles):
    """Remove all hook handles returned from register_hook."""
    for h in handles:
        try:
            h.remove()
        except Exception:
            pass


def module_output_to_numpy(tensor_or_tuple):
    """Convert a module output (tensor or tuple) to a numpy array on CPU."""
    t = tensor_or_tuple
    # if the module returns a tuple/list, take the first element
    if isinstance(t, (list, tuple)):
        t = t[0]
    return t.detach().cpu().numpy()


def autolabel(rects, ax):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{0:.2f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')


def prob_img(probs):
    """
    Create a bar chart of probabilities and return base64-encoded PNG.
    Accepts probs as a torch.Tensor or numpy array.
    """
    # convert to numpy if it's a torch Tensor
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()

    # Ensure probs is 1-D with length 10
    probs = np.asarray(probs).flatten()

    fig, ax = plt.subplots(figsize=(8, 4))
    rects = ax.bar(range(len(probs)), probs)
    ax.set_xticks(range(len(probs)))
    ax.set_xticklabels([str(i) for i in range(len(probs))])
    ax.set_ylim(0, 110)
    ax.set_title('Probability % of Digit by Model')
    autolabel(rects, ax)

    buf = BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png')
    plt.close(fig)
    probencoded = base64.b64encode(buf.getvalue()).decode('utf-8')
    return probencoded


def interpretability_img(save_output):
    """
    Create an interpretability grid image from the first saved conv-layer output.
    Returns base64-encoded PNG string. If no saved outputs, returns empty string.
    """
    if not getattr(save_output, 'outputs', None):
        return ""

    # convert to numpy
    images = module_output_to_numpy(save_output.outputs[0])

    # Expected shape: (batch, channels, height, width)
    if images.ndim != 4:
        # try to reshape/handle gracefully
        try:
            images = images.reshape((1, images.shape[0], images.shape[1], images.shape[2]))
        except Exception:
            return ""

    fig = plt.figure(figsize=(12, 12))
    plt.suptitle("Interpretability by Model", fontsize=20)

    num_to_show = min(16, images.shape[1])
    for idx in range(num_to_show):
        ax = fig.add_subplot(4, 4, idx + 1)
        # select first example in batch and the idx-th channel / filter
        img = images[0, idx]
        ax.imshow(img, cmap='gray', interpolation='nearest')
        ax.axis('off')

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    buf = BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    interpretencoded = base64.b64encode(buf.getvalue()).decode('utf-8')
    return interpretencoded


def mnist_prediction(img):
    """
    img: torch tensor shaped (1, 1, 28, 28) or similar
    Returns: predicted class (int), probencoded (base64 png), interpretencoded (base64 png)
    """
    save_output, handles = register_hook()
    save_output.clear()

    # ensure image on device
    img = img.to(DEVICE, dtype=torch.float)

    with torch.no_grad():
        # forward pass
        try:
            outputs = MODEL(x=img)   # keep original call if model expects keyword
        except TypeError:
            outputs = MODEL(img)     # fallback to positional

    # probabilities: original code used torch.exp(outputs.data)[0] * 100
    probs = torch.exp(outputs.data)[0] * 100
    probencoded = prob_img(probs)

    interpretencoded = interpretability_img(save_output)

    # cleanup hooks
    remove_hooks(handles)
    save_output.clear()

    # predicted class
    _, output = torch.max(outputs.data, 1)
    pred = module_output_to_numpy(output)
    return int(pred[0]), probencoded, interpretencoded


@app.route("/process", methods=["GET", "POST"])
def process():
    # request.get_data() returns bytes, decode to string
    raw = request.get_data().decode('utf-8', errors='ignore')

    # Expecting a Data URL like: data:image/png;base64,XXXX
    if ',' in raw:
        offset = raw.find(',') + 1
        b64data = raw[offset:]
    else:
        # if the client sent plain base64, try that
        b64data = raw.strip()

    try:
        img_bytes = base64.b64decode(b64data)
    except Exception as e:
        return jsonify({'error': 'Invalid image data', 'details': str(e)}), 400

    try:
        img = Image.open(BytesIO(img_bytes)).convert('L')
    except Exception as e:
        return jsonify({'error': 'Cannot open image', 'details': str(e)}), 400

    img = img.resize((28, 28))
    arr = np.array(img, dtype=np.float32)
    # normalize / invert if needed by your model — keep as original behaviour here
    arr = arr.reshape((1, 28, 28))
    tensor = torch.tensor(arr, dtype=torch.float).unsqueeze(0)  # shape (1,1,28,28)

    data, probencoded, interpretencoded = mnist_prediction(tensor)

    response = {
        'data': str(data),
        'probencoded': str(probencoded),
        'interpretencoded': str(interpretencoded),
    }
    return jsonify(response)


@app.route("/", methods=["GET", "POST"])
def start():
    return render_template("default.html")


if __name__ == "__main__":
    # load model
    MODEL = MnistModel(classes=10)
    MODEL.load_state_dict(torch.load('checkpoint/mnist.pt', map_location=DEVICE))
    MODEL.to(DEVICE)
    MODEL.eval()
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG_MODE)
