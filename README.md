# Welcome to `mega-crit`

A sibling within the `mega-seg` family, `mega-crit` stands on it's own as an important tool for training and quantifying the quality of machine learning networks. `mega-crit` provides a library of ever-growing criterion that can stand alone or be composed into a performance validation suite. We chose to split criterion into two separate categories: differentiable **losses** and non-differentiable **metrics**.

## What is available in `mega-crit`

Our library includes the following **losses**:

- Cross Entropy Loss (CE)
- Soft Dice Similarity Coefficient (DSC)
- CE + DSC
- HTLS (TODO: CITE)

And the following **metrics**:

- Average Surface Distance (TODO: CITE)
- Hard Dice Similarity Coefficient
- Hausdorff Distance

## How to use `mega-crit`

We expose an API that allows for easy configuration of metrics and losses. It is very important to know the inner-workings  of your metrics and losses before use! Different configurations can lead to radically different experimental conclusions.

### Using a Loss Function

```python
from mega_crit.criterion.losses.soft_dice import SoftDice

soft_dice = SoftDice()

dice_loss = soft_dice(pred_vol, gt_vol)
```

### Using the General Criterion Object
