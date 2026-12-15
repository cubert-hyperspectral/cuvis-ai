"""Tests for loss leaf nodes."""

import math

import pytest
import torch
import torch.nn.functional as F
from cuvis_ai_schemas.enums import NodeTag

from cuvis_ai.node.losses import (
    VOID_LABEL_DEFAULT,
    AnomalyBCEWithLogits,
    CrossEntropyLoss,
    DiceLoss,
    DistinctnessLoss,
    MSEReconstructionLoss,
    OHEMCrossEntropyLoss,
    OrthogonalityLoss,
)
from cuvis_ai_core.node.node import Node

pytestmark = pytest.mark.unit


@pytest.fixture
def distinctness_loss_node():
    """Create a DistinctnessLoss node for testing."""
    return DistinctnessLoss(weight=1.0, eps=1e-6)


@pytest.fixture
def selection_weights_3x5():
    """Create 3x5 selection weights for testing."""
    return torch.randn(3, 5, requires_grad=True)


@pytest.fixture
def selection_weights_various():
    """Create selection weights with various channel counts."""
    return {
        "2_channels": torch.randn(2, 10, requires_grad=True),
        "3_channels": torch.randn(3, 15, requires_grad=True),
        "5_channels": torch.randn(5, 20, requires_grad=True),
        "10_channels": torch.randn(10, 30, requires_grad=True),
    }


class TestOrthogonalityLoss:
    """Tests for OrthogonalityLoss."""

    def test_initialization(self):
        """Test OrthogonalityLoss initialization."""
        loss_node = OrthogonalityLoss(weight=2.0)
        assert loss_node.weight == 2.0
        assert isinstance(loss_node, Node)

    def test_compute_loss(self, trainable_pca):
        """Test orthogonality loss computation."""
        loss_node = OrthogonalityLoss(weight=1.0)

        # Get components from the PCA node (private attribute, not port)
        components = trainable_pca._components

        # Compute loss using forward()
        outputs = loss_node.forward(components=components)

        # Check loss is scalar tensor
        loss = outputs["loss"]
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
        assert loss.requires_grad

    def test_loss_weighting(self, trainable_pca):
        """Test that weight parameter scales loss correctly."""
        loss_node_1x = OrthogonalityLoss(weight=1.0)
        loss_node_2x = OrthogonalityLoss(weight=2.0)

        components = trainable_pca._components

        outputs_1x = loss_node_1x.forward(components=components)
        outputs_2x = loss_node_2x.forward(components=components)

        loss_1x = outputs_1x["loss"]
        loss_2x = outputs_2x["loss"]

        # 2x weight should give approximately 2x loss
        assert torch.allclose(loss_2x, loss_1x * 2.0, rtol=1e-5)

    def test_loss_decreases_with_training(self, trainable_pca):
        """Test that loss can decrease with gradient updates."""
        import copy

        pca = copy.deepcopy(trainable_pca)
        loss_node = OrthogonalityLoss(weight=1.0)

        # Degrade orthogonality so there's something to optimize
        pca._components.data += 0.1 * torch.randn_like(pca._components)

        optimizer = torch.optim.SGD(pca.parameters(), lr=0.01)

        # Initial loss (should be non-trivial now)
        outputs_initial = loss_node.forward(components=pca._components)
        initial_value = outputs_initial["loss"].item()

        # Loss should be significantly above zero
        assert initial_value > 1e-6

        # Train for a few steps
        for _ in range(10):
            optimizer.zero_grad()
            outputs = loss_node.forward(components=pca._components)
            outputs["loss"].backward()
            optimizer.step()

        # Final loss
        outputs_final = loss_node.forward(components=pca._components)
        final_value = outputs_final["loss"].item()

        # Loss should decrease (components becoming more orthogonal)
        assert final_value < initial_value


class TestAnomalyBCEWithLogits:
    """Tests for AnomalyBCEWithLogits loss."""

    def test_initialization(self):
        """Test AnomalyBCEWithLogits initialization."""
        loss_node = AnomalyBCEWithLogits(pos_weight=2.0, reduction="mean")
        assert loss_node.pos_weight == 2.0
        assert loss_node.reduction == "mean"
        assert isinstance(loss_node, Node)

    def test_compute_loss_with_logits(self):
        """Test BCE loss computation with logits."""
        loss_node = AnomalyBCEWithLogits(pos_weight=1.0)

        # Create dummy scores (logits) and labels
        B, H, W = 2, 10, 10
        predictions = torch.randn(B, H, W, 1, requires_grad=True)  # Logits with gradient tracking
        targets = torch.randint(0, 2, (B, H, W, 1)).bool()

        # Compute loss using forward()
        outputs = loss_node.forward(predictions=predictions, targets=targets)

        # Check loss
        loss = outputs["loss"]
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
        assert loss.requires_grad  # Now should be True since inputs require grad

    def test_compute_loss_with_4d_tensors(self):
        """Test BCE loss with 4D tensors [B, H, W, 1]."""
        loss_node = AnomalyBCEWithLogits()

        # Create 4D tensors
        B, H, W = 2, 10, 10
        predictions = torch.randn(B, H, W, 1)
        targets = torch.randint(0, 2, (B, H, W, 1)).bool()

        # Should handle 4D tensors correctly
        outputs = loss_node.forward(predictions=predictions, targets=targets)

        loss = outputs["loss"]
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0

    def test_pos_weight_effect(self):
        """Test that pos_weight affects loss calculation."""
        # Create imbalanced data (more negatives)
        B, H, W = 2, 10, 10
        predictions = torch.randn(B, H, W, 1)
        targets = torch.zeros(B, H, W, 1, dtype=torch.bool)
        targets[0, 0, 0, 0] = True  # Only one positive example

        # Loss with pos_weight=1
        loss_node_1 = AnomalyBCEWithLogits(pos_weight=1.0)
        outputs_1 = loss_node_1.forward(predictions=predictions, targets=targets)
        loss_1 = outputs_1["loss"]

        # Loss with pos_weight=10 (emphasize rare positives)
        loss_node_10 = AnomalyBCEWithLogits(pos_weight=10.0)
        outputs_10 = loss_node_10.forward(predictions=predictions, targets=targets)
        loss_10 = outputs_10["loss"]

        # Higher pos_weight should give different loss
        assert not torch.allclose(loss_1, loss_10)

    def test_no_labels_raises_error(self):
        """Test that missing labels raises error."""
        loss_node = AnomalyBCEWithLogits()

        predictions = torch.randn(2, 10, 10, 1)

        # forward() with missing required input should raise TypeError
        with pytest.raises(TypeError):
            loss_node.forward(predictions=predictions)


class TestMSEReconstructionLoss:
    """Tests for MSEReconstructionLoss."""

    def test_initialization(self):
        """Test MSEReconstructionLoss initialization."""
        loss_node = MSEReconstructionLoss(reduction="mean")
        assert loss_node.reduction == "mean"
        assert isinstance(loss_node, Node)

    def test_compute_loss_with_labels(self):
        """Test MSE loss with target."""
        loss_node = MSEReconstructionLoss()

        # Create reconstruction and target
        reconstruction = torch.randn(2, 10, 10, 5, requires_grad=True)  # Enable gradient tracking
        target = torch.randn(2, 10, 10, 5)

        # Compute loss using forward()
        outputs = loss_node.forward(reconstruction=reconstruction, target=target)

        # Check loss
        loss = outputs["loss"]
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
        assert loss.requires_grad  # Now should be True since reconstruction requires grad

    def test_compute_loss_with_target(self):
        """Test MSE loss with explicit target parameter."""
        loss_node = MSEReconstructionLoss()

        reconstruction = torch.randn(2, 10, 10, 5)
        target = torch.randn(2, 10, 10, 5)

        # Compute loss using forward()
        outputs = loss_node.forward(reconstruction=reconstruction, target=target)

        loss = outputs["loss"]
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0

    def test_no_target_raises_error(self):
        """Test that missing target raises error."""
        loss_node = MSEReconstructionLoss()

        reconstruction = torch.randn(2, 10, 10, 5)

        # forward() with missing required input should raise TypeError
        with pytest.raises(TypeError):
            loss_node.forward(reconstruction=reconstruction)

    def test_shape_mismatch_raises_error(self):
        """Test that shape mismatch raises error."""
        loss_node = MSEReconstructionLoss()

        reconstruction = torch.randn(2, 10, 10, 5)
        target = torch.randn(2, 10, 10, 3)  # Wrong shape

        with pytest.raises(ValueError, match="Shape mismatch"):
            loss_node.forward(reconstruction=reconstruction, target=target)

    def test_perfect_reconstruction_zero_loss(self):
        """Test that perfect reconstruction gives near-zero loss."""
        loss_node = MSEReconstructionLoss()

        target = torch.randn(2, 10, 10, 5)
        reconstruction = target.clone()

        outputs = loss_node.forward(reconstruction=reconstruction, target=target)
        loss = outputs["loss"]

        # Loss should be very small
        assert loss.item() < 1e-10


class TestDistinctnessLoss:
    """Tests for DistinctnessLoss with matrix vs loop comparison."""

    def test_matrix_vs_loop_computation(self, distinctness_loss_node, selection_weights_various):
        """Test that matrix computation produces identical results to loop computation."""
        for name, weights in selection_weights_various.items():
            # Compute loss using the optimized node (matrix-based)
            node_output = distinctness_loss_node.forward(selection_weights=weights)
            matrix_loss = node_output["loss"]

            # Compute loss using loop-based approach for comparison
            w_norm = F.normalize(weights, p=2, dim=-1, eps=1e-6)
            num_channels = w_norm.shape[0]

            if num_channels < 2:
                expected_loss = torch.zeros((), device=weights.device, dtype=weights.dtype)
            else:
                cos_sum = torch.zeros((), device=w_norm.device, dtype=w_norm.dtype)
                num_pairs = 0

                for i in range(num_channels):
                    for j in range(i + 1, num_channels):
                        cos_ij = F.cosine_similarity(w_norm[i], w_norm[j], dim=0, eps=1e-6)
                        cos_sum = cos_sum + cos_ij
                        num_pairs += 1

                expected_loss = (
                    cos_sum / float(num_pairs)
                    if num_pairs > 0
                    else torch.zeros((), device=w_norm.device, dtype=w_norm.dtype)
                )

            # Compare results
            assert torch.allclose(matrix_loss, expected_loss, rtol=1e-5, atol=1e-7), (
                f"Failed for {name}"
            )

    def test_edge_cases(self, distinctness_loss_node):
        """Test edge cases like single channel."""
        # Single channel - should return zero loss
        single_channel = torch.randn(1, 10, requires_grad=True)
        output = distinctness_loss_node.forward(selection_weights=single_channel)
        assert output["loss"].item() == 0.0

        # Zero channels - should return zero loss
        zero_channels = torch.randn(0, 10, requires_grad=True)
        output = distinctness_loss_node.forward(selection_weights=zero_channels)
        assert output["loss"].item() == 0.0

    def test_one_hot_selection_of_different_bands(self, distinctness_loss_node):
        """A hard one-hot selection of three different bands gives 0, not NaN.

        This is what ConcreteChannelMixer(use_hard_inference=True) hands the loss at VAL:
        every pairwise cosine is 0.
        """
        weights = torch.zeros(3, 61)
        weights[0, 40] = weights[1, 56] = weights[2, 58] = 1.0
        weights.requires_grad_(True)

        loss = distinctness_loss_node.forward(selection_weights=weights)["loss"]
        loss.backward()

        assert loss.item() == 0.0
        assert torch.isfinite(weights.grad).all()

    def test_zero_cosine_pairs_count_in_the_mean(self, distinctness_loss_node):
        """Pairs with cosine 0 count in the mean over all i < j pairs."""
        weights = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])

        loss = distinctness_loss_node.forward(selection_weights=weights)["loss"]

        # cos(0, 1) = 0, cos(0, 2) = cos(1, 2) = 1 / sqrt(2), over 3 pairs
        expected = torch.tensor(2.0**0.5 / 3.0)
        assert torch.allclose(loss, expected, atol=1e-7)

    def test_many_identical_rows_stay_finite_in_float16(self, distinctness_loss_node):
        """364 identical rows give 66066 pairs at cosine 1, past the float16 maximum of 65504.

        The mean is 1; summing the pairs before dividing would overflow to inf.
        """
        weights = torch.ones(364, 5, dtype=torch.float16)

        loss = distinctness_loss_node.forward(selection_weights=weights)["loss"]

        assert torch.isfinite(loss)
        assert loss.item() == pytest.approx(1.0, abs=1e-2)

    def test_gradient_flow(self, distinctness_loss_node, selection_weights_3x5):
        """Test that gradients flow correctly through the loss."""
        weights = selection_weights_3x5
        output = distinctness_loss_node.forward(selection_weights=weights)
        loss = output["loss"]

        # Should be able to compute gradients
        loss.backward()
        assert weights.grad is not None
        assert torch.any(weights.grad != 0)

    def test_weight_parameter(self, distinctness_loss_node, selection_weights_3x5):
        """Test that weight parameter scales loss correctly."""
        weights = selection_weights_3x5

        # Test with weight=1.0
        output_1x = distinctness_loss_node.forward(selection_weights=weights)
        loss_1x = output_1x["loss"]

        # Test with weight=2.0
        loss_node_2x = DistinctnessLoss(weight=2.0, eps=1e-6)
        output_2x = loss_node_2x.forward(selection_weights=weights)
        loss_2x = output_2x["loss"]

        # 2x weight should give exactly 2x loss
        assert torch.allclose(loss_2x, loss_1x * 2.0, rtol=1e-6)


class TestLossNodeProtocol:
    """Tests for loss node protocol compliance."""

    def test_all_losses_are_loss_nodes(self):
        """Test that all loss classes inherit from LossNode."""
        loss_classes = [
            OrthogonalityLoss,
            AnomalyBCEWithLogits,
            MSEReconstructionLoss,
            DistinctnessLoss,
        ]

        for loss_class in loss_classes:
            assert issubclass(loss_class, Node)

    def test_all_losses_have_forward(self):
        """Test that all losses implement forward."""
        loss_classes = [
            OrthogonalityLoss(weight=1.0),
            AnomalyBCEWithLogits(),
            MSEReconstructionLoss(),
            DistinctnessLoss(),
            DiceLoss(),
            CrossEntropyLoss(),
        ]

        for loss_node in loss_classes:
            assert hasattr(loss_node, "forward")
            assert callable(loss_node.forward)
            assert "loss" in loss_node.OUTPUT_SPECS


def _seg_batch(num_classes: int = 2, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Small BHWC logits + integer mask pair for the segmentation losses."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(2, 8, 8, num_classes, generator=g, requires_grad=True)
    targets = torch.randint(0, num_classes, (2, 8, 8), generator=g, dtype=torch.int32)
    return logits, targets


class TestDiceLoss:
    """Tests for DiceLoss."""

    def test_initialization(self):
        """Test DiceLoss initialization and hparams."""
        node = DiceLoss(weight=2.0, ignore_index=255, include_background=False, eps=1e-5)
        assert node.weight == 2.0
        assert node.ignore_index == 255
        assert node.include_background is False
        assert node.eps == 1e-5
        assert isinstance(node, Node)

    def test_matches_manual_soft_dice(self):
        """Vectorized node output equals a hand-computed soft Dice."""
        logits, targets = _seg_batch(num_classes=3)
        out = DiceLoss(weight=1.0).forward(logits=logits, targets=targets)["loss"]

        probs = torch.softmax(logits.permute(0, 3, 1, 2), dim=1)
        onehot = F.one_hot(targets.long(), 3).permute(0, 3, 1, 2).to(probs.dtype)
        inter = (probs * onehot).sum((0, 2, 3))
        denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
        expected = 1.0 - ((2.0 * inter + 1e-6) / (denom + 1e-6)).mean()
        assert torch.allclose(out, expected, atol=1e-6)

    def test_perfect_prediction_near_zero(self):
        """Extreme logits matching the targets drive the loss toward zero."""
        _, targets = _seg_batch(num_classes=2)
        logits = F.one_hot(targets.long(), 2).float() * 100.0  # [B,H,W,K]
        loss = DiceLoss().forward(logits=logits, targets=targets)["loss"]
        assert loss.item() < 1e-4

    def test_weight_scaling(self):
        """Doubling weight doubles the loss."""
        logits, targets = _seg_batch()
        l1 = DiceLoss(weight=1.0).forward(logits=logits, targets=targets)["loss"]
        l2 = DiceLoss(weight=2.0).forward(logits=logits, targets=targets)["loss"]
        assert torch.allclose(2.0 * l1, l2, atol=1e-7)

    def test_gradient_flows(self):
        """Loss backpropagates to the logits."""
        logits, targets = _seg_batch()
        loss = DiceLoss().forward(logits=logits, targets=targets)["loss"]
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_include_background_changes_loss(self):
        """Dropping class 0 from the mean changes the multiclass loss."""
        logits, targets = _seg_batch(num_classes=3)
        with_bg = DiceLoss(include_background=True).forward(logits=logits, targets=targets)
        without_bg = DiceLoss(include_background=False).forward(logits=logits, targets=targets)
        assert not torch.allclose(with_bg["loss"], without_bg["loss"])

    def test_ignore_index_excludes_pixels(self):
        """Marking every mismatching pixel ignored leaves a near-perfect Dice."""
        _, targets = _seg_batch(num_classes=2)
        logits = F.one_hot(targets.long(), 2).float() * 100.0
        corrupted = targets.clone()
        corrupted[:, :4] = 1 - corrupted[:, :4]  # break the top half...
        corrupted_marked = corrupted.clone()
        corrupted_marked[:, :4] = 255  # ...then exclude it
        broken = DiceLoss().forward(logits=logits, targets=corrupted)["loss"]
        ignored = DiceLoss(ignore_index=255).forward(logits=logits, targets=corrupted_marked)
        assert broken.item() > 0.1
        assert ignored["loss"].item() < 1e-3

    def test_binary_single_logit_head(self):
        """K == 1 logits use the sigmoid/binary formulation."""
        g = torch.Generator().manual_seed(1)
        targets = torch.randint(0, 2, (2, 8, 8), generator=g, dtype=torch.int32)
        logits = (targets.float() * 200.0 - 100.0).unsqueeze(-1)  # [B,H,W,1]
        loss = DiceLoss().forward(logits=logits, targets=targets)["loss"]
        assert loss.item() < 1e-4

    def test_binary_ignore_index_excludes_pixels(self):
        """The K == 1 sigmoid path honors ignore_index too."""
        g = torch.Generator().manual_seed(3)
        targets = torch.randint(0, 2, (2, 8, 8), generator=g, dtype=torch.int32)
        logits = (targets.float() * 200.0 - 100.0).unsqueeze(-1)  # [B,H,W,1]
        corrupted = targets.clone()
        corrupted[:, :4] = 1 - corrupted[:, :4]
        corrupted_marked = corrupted.clone()
        corrupted_marked[:, :4] = 255
        broken = DiceLoss().forward(logits=logits, targets=corrupted)["loss"]
        ignored = DiceLoss(ignore_index=255).forward(logits=logits, targets=corrupted_marked)
        assert broken.item() > 0.1
        assert ignored["loss"].item() < 1e-3

    def test_out_of_range_target_raises(self):
        """A multiclass target outside [0, K) that is not ignore_index raises, naming the ids."""
        logits, targets = _seg_batch(num_classes=3)
        bad = targets.clone()
        bad[0, 0, 0] = 3
        with pytest.raises(ValueError, match=r"target ids span 0 to 3, outside 0 to 2"):
            DiceLoss().forward(logits=logits, targets=bad)

    def test_single_logit_head_counts_every_object_id_as_the_object(self):
        """On one logit every id other than 0 and ignore_index is the object, not id 1 alone."""
        g = torch.Generator().manual_seed(4)
        logits = torch.randn(2, 8, 8, 1, generator=g)
        categories = torch.randint(0, 8, (2, 8, 8), generator=g, dtype=torch.int32)
        binary = (categories > 0).to(torch.int32)
        node = DiceLoss()
        assert torch.allclose(
            node.forward(logits=logits, targets=categories)["loss"],
            node.forward(logits=logits, targets=binary)["loss"],
        )

    def test_none_means_no_void_label_and_is_kept(self):
        """ignore_index=None, the old default, still builds and stays None in the hparams."""
        node = DiceLoss(ignore_index=None)
        assert node.ignore_index is None
        assert node.hparams["ignore_index"] is None

    @pytest.mark.parametrize("num_classes", [1, 2])
    def test_without_a_void_label_category_ids_fold_and_train(self, num_classes):
        """With no void label the ids above 1 still fold into the object, forward and backward."""
        g = torch.Generator().manual_seed(5)
        logits = torch.randn(2, 8, 8, num_classes, generator=g, requires_grad=True)
        categories = torch.randint(0, 8, (2, 8, 8), generator=g, dtype=torch.int32)
        node = DiceLoss(ignore_index=None)
        loss = node.forward(logits=logits, targets=categories)["loss"]
        binary = (categories > 0).to(torch.int32)
        assert torch.allclose(loss, node.forward(logits=logits, targets=binary)["loss"])
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_without_a_void_label_on_three_classes_every_id_is_checked(self):
        """On K > 2 None marks no pixel void: in-range ids train, an id of K raises plainly."""
        logits, targets = _seg_batch(num_classes=3)
        node = DiceLoss(ignore_index=None)
        loss = node.forward(logits=logits, targets=targets)["loss"]
        assert torch.allclose(loss, DiceLoss().forward(logits=logits, targets=targets)["loss"])
        bad = targets.clone()
        bad[0, 0, 0] = 3
        with pytest.raises(
            ValueError, match=r"target ids span 0 to 3, outside 0 to 2 \(3 classes\)$"
        ):
            node.forward(logits=logits, targets=bad)

    def test_without_a_void_label_a_stray_minus_100_raises(self):
        """With no void label, -100 is an id like any other, and a negative id is no class."""
        targets = torch.zeros(1, 4, 4, dtype=torch.int32)
        targets[0, 0, 0] = -100
        with pytest.raises(ValueError, match="no id may be negative"):
            DiceLoss(ignore_index=None).forward(logits=torch.randn(1, 4, 4, 2), targets=targets)

    def test_ignore_index_1_on_two_class_logits_voids_every_object_id(self):
        """The fold comes before the void test, so with the void label 1 ids 2 and 7 turn void."""
        torch.manual_seed(6)
        logits = torch.randn(1, 4, 4, 2)
        targets = torch.zeros(1, 4, 4, dtype=torch.int32)
        targets[0, 0, :2] = 2
        targets[0, 1, :2] = 7
        other = logits.clone()
        other[0, :2, :2] = torch.randn(2, 2, 2) * 10.0
        node = DiceLoss(ignore_index=1)
        assert torch.allclose(
            node.forward(logits=logits, targets=targets)["loss"],
            node.forward(logits=other, targets=targets)["loss"],
            atol=1e-6,
        )


class TestCrossEntropyLoss:
    """Tests for CrossEntropyLoss."""

    def test_initialization(self):
        """Test CrossEntropyLoss initialization and hparams."""
        node = CrossEntropyLoss(weight=0.5, class_weights=[0.1, 1.0], ignore_index=7)
        assert node.weight == 0.5
        assert node.class_weights == [0.1, 1.0]
        assert node.ignore_index == 7
        assert isinstance(node, Node)

    def test_matches_functional_cross_entropy(self):
        """Node output equals F.cross_entropy on permuted logits."""
        logits, targets = _seg_batch(num_classes=4)
        out = CrossEntropyLoss().forward(logits=logits, targets=targets)["loss"]
        expected = F.cross_entropy(logits.permute(0, 3, 1, 2), targets.long())
        assert torch.allclose(out, expected, atol=1e-6)

    def test_class_weights_applied(self):
        """Per-class weights change the loss and match F.cross_entropy."""
        logits, targets = _seg_batch(num_classes=2)
        cw = [0.1, 10.0]
        out = CrossEntropyLoss(class_weights=cw).forward(logits=logits, targets=targets)["loss"]
        expected = F.cross_entropy(
            logits.permute(0, 3, 1, 2), targets.long(), weight=torch.tensor(cw)
        )
        assert torch.allclose(out, expected, atol=1e-6)
        plain = CrossEntropyLoss().forward(logits=logits, targets=targets)["loss"]
        assert not torch.allclose(out, plain)

    def test_ignore_index_matches_functional(self):
        """ignore_index excludes pixels exactly as F.cross_entropy does."""
        logits, targets = _seg_batch(num_classes=3)
        marked = targets.clone()
        marked[:, :2] = 255
        out = CrossEntropyLoss(ignore_index=255).forward(logits=logits, targets=marked)["loss"]
        expected = F.cross_entropy(logits.permute(0, 3, 1, 2), marked.long(), ignore_index=255)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_weight_scaling(self):
        """Doubling weight doubles the loss."""
        logits, targets = _seg_batch()
        l1 = CrossEntropyLoss(weight=1.0).forward(logits=logits, targets=targets)["loss"]
        l2 = CrossEntropyLoss(weight=2.0).forward(logits=logits, targets=targets)["loss"]
        assert torch.allclose(2.0 * l1, l2, atol=1e-7)

    def test_gradient_flows(self):
        """Loss backpropagates to the logits."""
        logits, targets = _seg_batch()
        loss = CrossEntropyLoss().forward(logits=logits, targets=targets)["loss"]
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_trailing_target_channel_squeezed(self):
        """A [B, H, W, 1] target is accepted and matches the [B, H, W] result."""
        logits, targets = _seg_batch()
        a = CrossEntropyLoss().forward(logits=logits, targets=targets)["loss"]
        b = CrossEntropyLoss().forward(logits=logits, targets=targets.unsqueeze(-1))["loss"]
        assert torch.allclose(a, b)

    def test_single_logit_head_raises(self):
        """K == 1 logits are rejected instead of silently yielding zero loss."""
        g = torch.Generator().manual_seed(2)
        targets = torch.randint(0, 2, (2, 8, 8), generator=g, dtype=torch.int32)
        logits = torch.randn(2, 8, 8, 1, generator=g)
        with pytest.raises(ValueError, match="single logit"):
            CrossEntropyLoss().forward(logits=logits, targets=targets)

    def test_class_weights_and_void_pixels_match_functional(self):
        """The mean over the pixels that are not void, weighted by class, as F.cross_entropy."""
        logits, targets = _seg_batch(num_classes=3)
        marked = targets.clone()
        marked[:, :2] = 255
        cw = [0.2, 1.0, 5.0]
        node = CrossEntropyLoss(class_weights=cw, ignore_index=255)
        out = node.forward(logits=logits, targets=marked)["loss"]
        expected = F.cross_entropy(
            logits.permute(0, 3, 1, 2), marked.long(), weight=torch.tensor(cw), ignore_index=255
        )
        assert torch.allclose(out, expected, atol=1e-6)

    def test_class_weights_on_two_class_logits_weigh_the_folded_ids(self):
        """Category ids fold into 1 before their class weight is looked up, as F.cross_entropy
        weighs the folded mask."""
        torch.manual_seed(3)
        logits = torch.randn(2, 8, 8, 2)
        targets = torch.randint(0, 8, (2, 8, 8), dtype=torch.int32)
        targets[:, 0] = 255
        cw = [0.3, 4.0]
        node = CrossEntropyLoss(class_weights=cw, ignore_index=255)
        folded = torch.where(targets == 255, targets, targets.clamp(max=1)).long()
        expected = F.cross_entropy(
            logits.permute(0, 3, 1, 2), folded, weight=torch.tensor(cw), ignore_index=255
        )
        assert torch.allclose(node.forward(logits=logits, targets=targets)["loss"], expected)

    def test_half_precision_sums_do_not_overflow(self):
        """More than 65504 pixels: the weighted sums run in float32, so float16 logits (true half
        precision) give the float32 loss, not inf / inf."""
        torch.manual_seed(4)
        logits = torch.randn(1, 256, 512, 2)
        targets = torch.randint(0, 2, (1, 256, 512), dtype=torch.int32)
        node = CrossEntropyLoss()
        half = node.forward(logits=logits.half(), targets=targets)["loss"]
        full = node.forward(logits=logits, targets=targets)["loss"]
        assert half.dtype == torch.float16
        assert torch.isfinite(half)
        assert torch.allclose(half.float(), full, atol=1e-2)

    @pytest.mark.parametrize("class_weights", [None, [0.3, 4.0]])
    def test_double_precision_keeps_its_precision(self, class_weights):
        """float64 logits (64-true) are summed in float64, not rounded through float32."""
        torch.manual_seed(5)
        logits = torch.randn(2, 8, 8, 2, dtype=torch.float64)
        targets = torch.randint(0, 2, (2, 8, 8), dtype=torch.int32)
        out = CrossEntropyLoss(class_weights=class_weights).forward(logits=logits, targets=targets)
        # the node keeps its class weights in a float32 buffer and converts them to the logits' dtype
        weight = None if class_weights is None else torch.tensor(class_weights).double()
        expected = F.cross_entropy(logits.permute(0, 3, 1, 2), targets.long(), weight=weight)
        assert out["loss"].dtype == torch.float64
        assert torch.allclose(out["loss"], expected, atol=1e-12, rtol=0.0)

    @pytest.mark.parametrize("class_weights", [None, [0.1, 10.0]])
    def test_a_batch_of_void_pixels_only_gives_a_zero_that_keeps_the_graph(self, class_weights):
        """Every pixel void: the loss is 0, not the 0 / 0 of F.cross_entropy's mean."""
        logits = torch.randn(1, 4, 4, 2, requires_grad=True)
        targets = torch.full((1, 4, 4), 255, dtype=torch.int32)
        node = CrossEntropyLoss(class_weights=class_weights, ignore_index=255)
        loss = node.forward(logits=logits, targets=targets)["loss"]
        assert loss.item() == 0.0
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.abs().sum() == 0

    def test_a_non_finite_weight_of_the_void_class_stays_out_of_the_mean(self):
        """Void pixels carry no class weight: an inf weight on the void label's class does not
        reach the divisor, as in F.cross_entropy."""
        logits = torch.zeros(1, 1, 3, 3)
        targets = torch.tensor([[[0, 1, 1]]], dtype=torch.int32)
        cw = [float("inf"), 2.0, 1.0]
        node = CrossEntropyLoss(class_weights=cw, ignore_index=0)
        expected = F.cross_entropy(
            logits.permute(0, 3, 1, 2), targets.long(), weight=torch.tensor(cw), ignore_index=0
        )
        assert torch.allclose(node.forward(logits=logits, targets=targets)["loss"], expected)

    @pytest.mark.parametrize("class_weights", [[-1.0, -1.0], [-3.0, 1.0]])
    def test_negative_class_weights_divide_as_functional(self, class_weights):
        """A negative weighted pixel count still divides, so the loss keeps F.cross_entropy's
        sign."""
        torch.manual_seed(7)
        logits = torch.randn(1, 4, 4, 2)
        targets = torch.zeros(1, 4, 4, dtype=torch.int32)
        targets[0, 0, 0] = 1
        node = CrossEntropyLoss(class_weights=class_weights)
        expected = F.cross_entropy(
            logits.permute(0, 3, 1, 2), targets.long(), weight=torch.tensor(class_weights)
        )
        out = node.forward(logits=logits, targets=targets)["loss"]
        assert torch.allclose(out, expected, atol=1e-6)

    def test_a_class_weight_of_0_drops_its_pixels_as_functional(self):
        """A class weighted 0 next to classes with weight: its pixels leave the sum and the
        divisor, as in F.cross_entropy."""
        logits, targets = _seg_batch(num_classes=3)
        cw = [0.0, 1.0, 2.0]
        node = CrossEntropyLoss(class_weights=cw)
        expected = F.cross_entropy(
            logits.permute(0, 3, 1, 2), targets.long(), weight=torch.tensor(cw)
        )
        assert torch.allclose(node.forward(logits=logits, targets=targets)["loss"], expected)

    def test_every_present_class_weighted_0_gives_a_zero_that_keeps_the_graph(self):
        """Only classes weighted 0 in the mask: nothing is left to weigh, so the loss is 0 with
        a zero gradient, not the 0 / 0 of F.cross_entropy's mean."""
        torch.manual_seed(8)
        logits = torch.randn(1, 4, 4, 3, requires_grad=True)
        targets = torch.randint(0, 2, (1, 4, 4), dtype=torch.int32)
        node = CrossEntropyLoss(class_weights=[0.0, 0.0, 1.0])
        loss = node.forward(logits=logits, targets=targets)["loss"]
        assert loss.item() == 0.0
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.abs().sum() == 0

    @pytest.mark.parametrize("bad", [float("inf"), float("nan")], ids=["inf", "nan"])
    def test_a_non_finite_weight_of_a_present_class_is_not_finite_as_functional(self, bad):
        """An inf or NaN weight on a class the mask holds gives a loss that is not finite, as
        F.cross_entropy's does; the node does not hide it."""
        logits, targets = _seg_batch(num_classes=3)
        assert (targets == 1).any()
        cw = [1.0, bad, 1.0]
        out = CrossEntropyLoss(class_weights=cw).forward(logits=logits, targets=targets)["loss"]
        expected = F.cross_entropy(
            logits.permute(0, 3, 1, 2), targets.long(), weight=torch.tensor(cw)
        )
        assert not torch.isfinite(out)
        torch.testing.assert_close(out, expected, equal_nan=True)

    def test_signed_weights_that_cancel_give_a_zero_that_keeps_the_graph(self):
        """Class weights whose weighted pixel count adds up to exactly 0: the loss is 0 with a
        finite zero gradient, where F.cross_entropy divides by 0."""
        torch.manual_seed(9)
        logits = torch.randn(1, 2, 2, 3, requires_grad=True)
        targets = torch.tensor([[[0, 1], [0, 1]]], dtype=torch.int32)
        node = CrossEntropyLoss(class_weights=[1.0, -1.0, 1.0])
        loss = node.forward(logits=logits, targets=targets)["loss"]
        assert loss.item() == 0.0
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() == 0


SEG_LOSSES = [DiceLoss, CrossEntropyLoss, OHEMCrossEntropyLoss]


def _keep_every_pixel(node_class: type, **kwargs) -> Node:
    """A segmentation loss over every pixel that is not void: OHEM then mines nothing away."""
    if node_class is OHEMCrossEntropyLoss:
        kwargs = {"ratio": 1e9, "min_kept": 0, **kwargs}
    return node_class(**kwargs)


@pytest.mark.parametrize("node_class", SEG_LOSSES, ids=lambda c: c.__name__)
class TestSegmentationLossesReadTheIdsOneWay:
    """DiceLoss, CrossEntropyLoss and OHEMCrossEntropyLoss share one id and void label rule."""

    def test_two_class_logits_fold_category_ids_like_a_binary_mask(self, node_class):
        """COCO category ids 0 to 7 train a two-class net as background against any object."""
        torch.manual_seed(0)
        logits = torch.randn(2, 8, 8, 2)
        categories = torch.randint(0, 8, (2, 8, 8), dtype=torch.int32)
        binary = (categories > 0).to(torch.int32)
        node = _keep_every_pixel(node_class)
        assert torch.allclose(
            node.forward(logits=logits, targets=categories)["loss"],
            node.forward(logits=logits, targets=binary)["loss"],
        )

    def test_the_logits_of_void_pixels_do_not_count(self, node_class):
        """Void pixels stay out of the loss: their logits can be anything."""
        torch.manual_seed(1)
        logits = torch.randn(2, 8, 8, 2)
        targets = torch.randint(0, 8, (2, 8, 8), dtype=torch.int32)
        targets[:, :3] = 255
        other = logits.clone()
        other[:, :3] = torch.randn(2, 3, 8, 2) * 10.0
        node = _keep_every_pixel(node_class, ignore_index=255)
        assert torch.allclose(
            node.forward(logits=logits, targets=targets)["loss"],
            node.forward(logits=other, targets=targets)["loss"],
            atol=1e-6,
        )

    def test_an_id_that_is_no_class_raises_one_message(self, node_class):
        """On K > 2 an id of K or more raises; on two classes a negative id does, the same way."""
        node = _keep_every_pixel(node_class)
        targets = torch.zeros(1, 4, 4, dtype=torch.int32)
        targets[0, 0, 0] = 4
        with pytest.raises(ValueError, match=r"target ids span 0 to 4, outside 0 to 3 \(4 classes"):
            node.forward(logits=torch.randn(1, 4, 4, 4), targets=targets)
        targets[0, 0, 0] = -1
        with pytest.raises(
            ValueError,
            match=r"target ids span -1 to 0, but only the void label ignore_index=-100 may be",
        ):
            node.forward(logits=torch.randn(1, 4, 4, 2), targets=targets)

    def test_the_default_void_label_is_minus_100(self, node_class):
        """PyTorch's -100 is the default void label: such pixels pass the id check."""
        node = node_class()
        assert node.ignore_index == VOID_LABEL_DEFAULT == -100
        assert node.hparams["ignore_index"] == -100
        targets = torch.zeros(1, 4, 4, dtype=torch.int32)
        targets[0, 0] = -100
        targets[0, 1, 0] = 3
        loss = node.forward(logits=torch.randn(1, 4, 4, 2), targets=targets)["loss"]
        assert torch.isfinite(loss)


def _per_pixel_ce(logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> torch.Tensor:
    """Unreduced F.cross_entropy of BHWC logits, [B, H, W]."""
    return F.cross_entropy(logits.permute(0, 3, 1, 2), targets.long(), reduction="none", **kwargs)


class TestOHEMCrossEntropyLoss:
    """Tests for OHEMCrossEntropyLoss."""

    def test_initialization(self):
        """Hparams are stored; the loss is not exportable."""
        node = OHEMCrossEntropyLoss(weight=0.5, ratio=2.0, min_kept=8, ignore_index=255)
        assert (node.weight, node.ratio, node.min_kept, node.ignore_index) == (0.5, 2.0, 8, 255)
        assert node.hparams == {"weight": 0.5, "ratio": 2.0, "min_kept": 8, "ignore_index": 255}
        assert NodeTag.ONNX not in node.get_tags()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"ratio": -1.0}, "ratio must be a finite number"),
            ({"ratio": float("inf")}, "ratio must be a finite number"),
            ({"ratio": True}, "ratio must be a finite number"),
            ({"min_kept": -1}, "min_kept must be an integer"),
            ({"min_kept": 2.7}, "min_kept must be an integer"),
            ({"min_kept": True}, "min_kept must be an integer"),
        ],
    )
    def test_invalid_ratio_or_min_kept_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            OHEMCrossEntropyLoss(**kwargs)

    def test_single_logit_head_raises(self):
        """Softmax over one logit is constant; refuse it as CrossEntropyLoss does."""
        targets = torch.zeros(2, 8, 8, dtype=torch.int32)
        targets[0, 2:5, 2:5] = 1
        with pytest.raises(ValueError, match="single logit"):
            OHEMCrossEntropyLoss().forward(logits=torch.randn(2, 8, 8, 1), targets=targets)

    def test_equals_plain_ce_when_all_pixels_kept(self):
        """With ratio and min_kept large enough to keep every pixel, OHEM is the plain mean."""
        torch.manual_seed(0)
        logits = torch.randn(2, 12, 10, 4)
        targets = torch.randint(0, 4, (2, 12, 10))
        ohem = OHEMCrossEntropyLoss(ratio=1e9, min_kept=2 * 12 * 10)
        plain = F.cross_entropy(logits.permute(0, 3, 1, 2), targets)
        assert torch.allclose(ohem.forward(logits, targets)["loss"], plain, atol=1e-6)

    def test_ratio_too_large_for_a_float_product_keeps_every_pixel(self):
        """ratio times the foreground count overflows to inf; k is still the whole background."""
        torch.manual_seed(0)
        logits = torch.randn(2, 12, 10, 4)
        targets = torch.randint(0, 4, (2, 12, 10))
        ohem = OHEMCrossEntropyLoss(ratio=1e308, min_kept=0)
        plain = F.cross_entropy(logits.permute(0, 3, 1, 2), targets)
        assert torch.allclose(ohem.forward(logits, targets)["loss"], plain, atol=1e-6)

    def test_drops_the_easy_background(self):
        """Four confidently wrong background pixels among easy ones: OHEM exceeds the mean."""
        logits = torch.zeros(1, 8, 8, 2)
        logits[..., 0] = 8.0  # confident and correct background
        logits[0, 0, :4, 0] = -8.0  # four pixels confidently predicted as foreground
        logits[0, 0, :4, 1] = 8.0
        targets = torch.zeros(1, 8, 8, dtype=torch.long)
        ohem = OHEMCrossEntropyLoss(ratio=1.0, min_kept=4).forward(logits, targets)["loss"]
        assert ohem > F.cross_entropy(logits.permute(0, 3, 1, 2), targets)
        # Exactly the four hard pixels are kept.
        assert torch.allclose(ohem, _per_pixel_ce(logits, targets)[0, 0, :4].mean())

    def test_golden_kept_set(self):
        """All foreground plus the top k = clamp(ratio * n_fg, min_kept, n_bg) background."""
        torch.manual_seed(2)
        logits = torch.randn(2, 8, 8, 2)
        targets = (torch.rand(2, 8, 8) > 0.8).long()
        loss = OHEMCrossEntropyLoss(ratio=2.0, min_kept=8).forward(logits, targets)["loss"]

        per_pixel = _per_pixel_ce(logits, targets)
        fg = targets > 0
        k = min(max(int(2.0 * max(int(fg.sum()), 1)), 8), int((~fg).sum()))
        expected = torch.cat([per_pixel[fg], torch.topk(per_pixel[~fg], k).values]).mean()
        assert torch.allclose(loss, expected)

    def test_no_foreground_keeps_min_kept_and_has_a_gradient(self):
        """A batch of background only mines the hardest min_kept pixels."""
        logits, _ = _seg_batch(num_classes=3)
        targets = torch.zeros(2, 8, 8, dtype=torch.int32)
        loss = OHEMCrossEntropyLoss(min_kept=16).forward(logits, targets)["loss"]
        expected = torch.topk(_per_pixel_ce(logits, targets).flatten(), 16).values.mean()
        assert torch.allclose(loss, expected)
        loss.backward()
        assert logits.grad is not None and logits.grad.abs().sum() > 0

    def test_ignore_index_excludes_void_pixels(self):
        """Void pixels do not count; keeping everything gives the mean over valid pixels."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 4, 2)
        targets = torch.zeros(1, 4, 4, dtype=torch.int64)
        targets[0, 0, :] = 255  # a void row
        targets[0, 1, 0] = 1  # one foreground pixel
        ohem = OHEMCrossEntropyLoss(ratio=1e9, min_kept=64, ignore_index=255)
        per_pixel = _per_pixel_ce(logits, targets, ignore_index=255)
        expected = per_pixel[targets != 255].mean()
        assert torch.allclose(ohem.forward(logits, targets)["loss"], expected)

    def test_void_pixels_never_dilute_the_kept_set(self):
        """When k is clamped to a small background pool, the zero-loss void pixels stay out."""
        torch.manual_seed(1)
        logits = torch.randn(1, 2, 4, 3)
        targets = torch.full((1, 2, 4), 255, dtype=torch.int64)
        targets[0, 0, :2] = 0  # two valid background pixels, the rest void
        loss = OHEMCrossEntropyLoss(min_kept=4096, ignore_index=255).forward(logits, targets)
        per_pixel = _per_pixel_ce(logits, targets, ignore_index=255)
        assert torch.allclose(loss["loss"], per_pixel[targets == 0].mean())
        assert loss["loss"] > per_pixel.mean()  # the diluted value would be smaller

    def test_fallback_averages_only_the_valid_pixels(self):
        """Nothing kept (no foreground, ratio and min_kept 0): void padding leaves the loss as is."""
        node = OHEMCrossEntropyLoss(ratio=0.0, min_kept=0, ignore_index=255)
        logits = torch.zeros(1, 1, 4, 2)
        alone = node.forward(logits[:, :, :1], torch.zeros(1, 1, 1, dtype=torch.int64))["loss"]
        padded = node.forward(logits, torch.tensor([[[0, 255, 255, 255]]]))["loss"]
        assert torch.allclose(alone, torch.tensor(math.log(2.0)))
        assert torch.allclose(padded, alone)

    def test_all_void_batch_gives_a_zero_that_keeps_the_graph(self):
        """Every pixel void: the loss is 0 and backward still runs, with zero gradients."""
        logits = torch.randn(1, 2, 2, 3, requires_grad=True)
        targets = torch.full((1, 2, 2), 255, dtype=torch.int64)
        loss = OHEMCrossEntropyLoss(ignore_index=255).forward(logits, targets)["loss"]
        assert loss.item() == 0.0
        loss.backward()
        assert logits.grad is not None and logits.grad.abs().sum() == 0

    def test_no_foreground_keeps_the_larger_of_ratio_and_min_kept(self):
        """Without foreground k counts one foreground pixel: ratio 3 over min_kept 1 keeps 3."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 4, 2)
        targets = torch.zeros(1, 4, 4, dtype=torch.int64)
        loss = OHEMCrossEntropyLoss(ratio=3.0, min_kept=1).forward(logits, targets)["loss"]
        expected = torch.topk(_per_pixel_ce(logits, targets).flatten(), 3).values.mean()
        assert torch.allclose(loss, expected)

    @pytest.mark.parametrize("ignore_index", [0, 1])
    def test_ignore_index_0_or_1_removes_a_class_on_two_class_logits(self, ignore_index):
        """0 makes every background pixel void; 1 folds every object id into the void label."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 4, 2)
        targets = torch.randint(0, 3, (1, 4, 4))  # ids 0, 1 and 2
        node = OHEMCrossEntropyLoss(ratio=1e9, min_kept=0, ignore_index=ignore_index)
        kept = targets != 0 if ignore_index == 0 else targets == 0
        labels = (targets > 0).long()  # the fold: every object id trains as class 1
        expected = _per_pixel_ce(logits, labels)[kept].mean()
        assert torch.allclose(node.forward(logits, targets)["loss"], expected)

    def test_two_class_logits_fold_category_ids_like_a_binary_mask(self):
        """COCO category ids 0 to 7 train a two-class net as background against any object."""
        torch.manual_seed(0)
        logits = torch.randn(2, 8, 8, 2)
        categories = torch.randint(0, 8, (2, 8, 8), dtype=torch.int32)
        binary = (categories > 0).to(torch.int32)
        node = OHEMCrossEntropyLoss(min_kept=16)
        assert torch.allclose(
            node.forward(logits, categories)["loss"], node.forward(logits, binary)["loss"]
        )

    def test_fold_keeps_the_ignore_index(self):
        """A void label survives the fold when it is the ignore_index."""
        torch.manual_seed(0)
        logits = torch.randn(2, 8, 8, 2)
        targets = torch.randint(0, 8, (2, 8, 8))
        targets[:, 0, :] = 255
        node = OHEMCrossEntropyLoss(ratio=1e9, min_kept=2 * 8 * 8, ignore_index=255)
        folded = torch.where(targets == 255, targets, targets.clamp(max=1))
        expected = _per_pixel_ce(logits, folded, ignore_index=255)[targets != 255].mean()
        assert torch.allclose(node.forward(logits, targets)["loss"], expected)

    def test_multiclass_out_of_range_ids_raise(self):
        """Only two-class logits fold; on K > 2 an id outside 0 to K-1 raises, naming the ids."""
        with pytest.raises(ValueError, match="target ids span 7 to 7"):
            OHEMCrossEntropyLoss().forward(torch.randn(2, 8, 8, 4), torch.full((2, 8, 8), 7))

    @pytest.mark.parametrize("num_classes", [2, 4])
    def test_a_negative_id_other_than_ignore_index_raises(self, num_classes):
        """A stray -1 next to the void label 255 is not a class: the node says so, not torch."""
        targets = torch.zeros(1, 8, 8, dtype=torch.int32)
        targets[0, 0, :2] = torch.tensor([-1, 255])
        with pytest.raises(ValueError, match="target ids span -1 to 0"):
            OHEMCrossEntropyLoss(ignore_index=255).forward(
                torch.randn(1, 8, 8, num_classes), targets
            )

    def test_void_label_and_folded_ids_pass_the_id_check(self):
        """ignore_index may lie outside the classes, and two-class logits take any id from 0 up."""
        targets = torch.tensor([[[0, 1, 2, 7], [255, 255, 0, 3]]], dtype=torch.int32)
        loss = OHEMCrossEntropyLoss(ignore_index=255).forward(torch.randn(1, 2, 4, 2), targets)
        assert torch.isfinite(loss["loss"])
        targets = torch.tensor([[[0, 1, 2, 3], [-100, -100, 0, 3]]], dtype=torch.int32)
        assert torch.isfinite(
            OHEMCrossEntropyLoss().forward(torch.randn(1, 2, 4, 4), targets)["loss"]
        )

    def test_weight_scaling_and_trailing_target_channel(self):
        """weight scales the loss; a [B, H, W, 1] target matches the [B, H, W] one."""
        logits, targets = _seg_batch(num_classes=3)
        one = OHEMCrossEntropyLoss(min_kept=16).forward(logits, targets)["loss"]
        two = OHEMCrossEntropyLoss(weight=2.0, min_kept=16).forward(logits, targets)["loss"]
        squeezed = OHEMCrossEntropyLoss(min_kept=16).forward(logits, targets.unsqueeze(-1))
        assert torch.allclose(2.0 * one, two)
        assert torch.allclose(one, squeezed["loss"])

    def test_reload_keeps_the_hparams(self, tmp_path):
        """A saved pipeline rebuilds the loss with its hparams."""
        from cuvis_ai_core.pipeline.factory import PipelineBuilder

        hparams = {"weight": 0.5, "ratio": 2.0, "min_kept": 8, "ignore_index": 255}
        config = {
            "metadata": {"name": "ohem_reload"},
            "nodes": [
                {
                    "name": "ohem",
                    "class_name": "cuvis_ai.node.losses.OHEMCrossEntropyLoss",
                    "hparams": hparams,
                }
            ],
            "connections": [],
        }
        yaml_path = tmp_path / "ohem.yaml"
        PipelineBuilder().build_from_config(config).save_to_file(yaml_path, save_weights=False)
        (loaded,) = PipelineBuilder().build_from_config(yaml_path).nodes
        assert isinstance(loaded, OHEMCrossEntropyLoss)
        assert loaded.hparams == hparams


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
