"""Train the full-image comparison using the same labels and split as the ROI model."""

if __package__ in (None, ""):
    from train_vit import main
else:
    from tools.train_vit import main


if __name__ == "__main__":
    main(full_image=True)
