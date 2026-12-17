# Neural Network from Scratch (NumPy) on MNIST

A fully-connected neural network written with **only NumPy**: no PyTorch, TensorFlow or scikit-learn. Forward pass, backpropagation, softmax cross-entropy, dropout, SGD with momentum and Adam are all implemented by hand. It is trained on MNIST handwritten digits.

I built this to properly understand what `loss.backward()` and `optimizer.step()` actually do, instead of treating them as magic.

**Result: 98.49% test accuracy** (151 mistakes out of 10,000) with a 784-256-128-10 network (235k parameters). Training takes about 1 minute on a laptop CPU.

![training curves](images/training_curves.png)

## What's implemented

| File | Contents |
|---|---|
| `nn/layers.py` | `Dense` (He init), `ReLU`, `Dropout` (inverted dropout) |
| `nn/losses.py` | numerically stable softmax + cross-entropy with a combined gradient |
| `nn/optim.py` | `SGD` (momentum, weight decay) and `Adam` (with bias correction) |
| `nn/model.py` | `Sequential` container: forward/backward, train/eval mode, save/load to `.npz` |
| `data.py` | downloads MNIST and parses the raw IDX binary format |
| `train.py` | mini-batch training loop, LR step decay, best-checkpoint saving, plots |
| `compare_optimizers.py` | SGD vs momentum vs Adam experiment |
| `predict.py` | classify your own image of a digit (MNIST-style preprocessing) |
| `tests/test_nn.py` | **gradient check** against numerical gradients, plus overfitting and save/load tests |

### The backprop part

Each layer stores what it needs in `forward()` and returns the gradient with respect to its input in `backward()`. For a dense layer `y = xW + b`:

```
dL/dW = xᵀ · dL/dy
dL/db = sum over batch of dL/dy
dL/dx = dL/dy · Wᵀ
```

Softmax and cross-entropy are combined, so the gradient on the logits is simply `(probs - one_hot) / batch_size`.

To check that backprop is correct, `tests/test_nn.py` perturbs every weight by ±1e-6 and compares the numerical gradient with the analytical one. The max relative error has to be below 1e-5. This matters because a buggy backprop often still trains a little, so the bug is easy to miss.

## Results

Settings: Adam (lr 1e-3, halved every 6 epochs), batch size 128, dropout 0.2, 20 epochs. 5,000 training images are held out as a validation set, and the best epoch on validation is kept.

| | Accuracy |
|---|---|
| Validation (best epoch) | 98.16% |
| **Test** | **98.49%** |

The most common confusions are 5→3, 7→2 and 9→4 (9 times each), then 4→9 (8). The worst digits are 8 (97.7%) and 9 (97.9%). The "most confident mistakes" below are honestly hard to read for a human too:

![mistakes](images/mistakes.png)

### Optimizer comparison

Same network, same initialisation and the same batch order, 8 epochs, no dropout:

![optimizers](images/optimizer_comparison.png)

| Optimizer | Val acc after 1 epoch | after 8 epochs |
|---|---|---|
| SGD (lr 0.05) | 91.1% | 96.5% |
| SGD + momentum 0.9 (lr 0.01) | 93.0% | 97.2% |
| Adam (lr 1e-3) | 95.5% | 97.6% |

Adam gets to 95% after one epoch, which takes plain SGD about five. The learning rates were picked by quick trial and error, not a proper search, so the gap might shrink with tuning.

## Running it

```bash
pip install -r requirements.txt
python train.py                 # downloads MNIST (~11 MB) on first run
python compare_optimizers.py
python predict.py my_digit.png  # draw a digit in Paint and try it
pytest tests
```

Options: `python train.py --optimizer sgd --lr 0.05 --epochs 10 --hidden 512 256 --dropout 0.3`

## What I'd try next

- A CNN layer (`Conv2D` with im2col) should push accuracy past 99%.
- Batch normalisation.
- A small drawing canvas (tkinter or Streamlit) so you can test it live instead of saving images.
