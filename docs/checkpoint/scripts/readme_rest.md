## Traps on the way

A model finds every shortcut that the images offer. Check any new model for these:

1. **File type.** Photos are JPEG files, AI images are often PNG files. A first model had also learned
   "WebP means AI": it called 31% of real photos AI as soon as they were saved as WebP. Now both
   classes are trained on the same kinds of re-saved copies.
2. **Position of the patches.** JPEG and WebP store a picture in blocks of 8 and 16 pixels. AI images
   have even sizes, so the patches at their quarter points start exactly on a block; in most photos
   they don't. A model used this: with patches moved by a few pixels it found only 43% instead of 89%
   of the AI images saved as JPEG. Now every patch starts on a block, and part of the training copies are
   moved at random. Moving the patches changes this model's average accuracy by {MOVED}
   (about 160 images per class from the images for choosing).
3. **Kinds of photos.** Trained only with stock photos and website images, a model called 72% of the
   project's own small photos AI. Now more than a dozen photo sources take part.
4. **Unequal copies.** The web and chat copies could not be made for all older training images, and
   there were more of AI images than of photos. A model trained that way leaned towards AI for such
   copies. Now both classes count the same inside every kind of copy.
5. **Kinds of pictures.** If only AI images show logos and charts, the model learns "flat picture means
   AI". The first version of 26 December did: it called 44 of 48 charts and drawings made by people AI.
   The same holds for video stills: both classes need them.
6. **Remembering.** The networks of 26 December were right on 98.9% of their own training images and on
   92.7% of similar images that they had not seen; for shrunk copies it was 94.4% and 80.4%. So the
   number for training images says little.

The project's `r2_blocks` model was checked for the second trap, too. Moving its patches by a few pixels
changes its average accuracy on 200 of the project's validation images per class by 0.5 to 1 point for
original and JPEG files and by 3 points for WebP files.

## How the model works

- Five 256 x 256 patches per image, each treated by the project's `preprocess_image`.
- The same 586 frequency features per patch as in `config_r2_blocks.yaml`.
- Two teams of small neural networks on these features give a score: one team judges each patch, the
  other the mean and the spread of all five patches. A third, very small model turns both scores into
  a probability. The {TEAM} networks of a team differ in their random start and order only, and their mean
  score counts. Each team is stored as one network, so the demo's code did not change.
- While the second team learns, half of its units are left out at random in every step. That keeps a
  network from remembering single images. For the first team it did not help.
- Models of the same kind as the project's SVM were tried first. On validation images they were
  right about 3 points less often, and more training images did not help them.
- The project plan excludes deep-learning detectors. These networks have two hidden layers and see
  only the 586 frequency values of a patch, never the picture. It is still one more reason to keep
  this model out of the research.
- It learned from 30,319 AI images from 66 families of AI tools and 29,008 real pictures, among them
  4,648 that are no photos, each in up to six versions. For 3,546 older images only the first three
  versions exist, because the images were no longer on disk.
- In the demo, the notes in the file are added to this score.
