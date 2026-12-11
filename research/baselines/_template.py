"""Copy this file to research/baselines/<your_model>.py and fill it in.

Then run:  python -m research.eval.run_baseline research.baselines.<your_model> --split val
"""
NAME = "my_model_name"          # unique; becomes the results file name


def load():
    # Load weights / start the engine ONCE here (not per image).
    def recognise(pil_image):
        # pil_image is an RGB PIL image of one handwritten word.
        # Return the predicted text, or (text, confidence_between_0_and_1).
        return ""
    return recognise
