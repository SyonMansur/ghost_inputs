# Ghost Inputs

Estimating Mario Kart 8 Deluxe controller inputs, stick (left / centre / right) and the drift button (R), from gameplay video alone.

The model is trained on world record time trials that include an on-screen input display. It then takes in new gameplay (without inputs) and predicts the inputs that match the gameplay. I use an ImageNet ResNet-18 to read each frame and a bidirectional GRU over ~1 s of frames to predict the stick direction and inputs for every frame.

## Files

- `extract.py` reads the input display in the training data.
- `prep.py` takes the videos, makes them 30 fps, blacks out the HUD, and creates a close-up crop of the kart.
- `model.py` has the ResNet-18 to read each frame with its difference from the previous frame, a second ResNet-18 to read the kart close-up, and a bidirectional GRU to make the input predictions.
- `predict.py` has the model slide over a new clip and creates per-frame probabilities.

## Results

Trained on 22 tracks, tested on 3 held-out tracks:

| | Stick (L/N/R) | R held |
|---|---|---|
| Always guess the most common | 36.7% | 65.2% |
| Full frame only | 66.5% | 84.6% |
| Full frame + kart close-up | 70.9% | 85.9% |

**Interesting Notes:**
- **The character matters a lot.** The kart close-up reads the character's arms and lean, so it only helps for characters seen in training: 84.5% on Mute City (Waluigi), but 44.0% on Mario Kart Stadium (Dry Bowser, who isn't in the training runs).
- **The stick during a drift is difficult.** While drifting, the stick changes how tight the turn is, not its direction.
