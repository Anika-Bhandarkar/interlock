"""One vector per piece: piece_vectors / piece_sides / rotate_piece_vectors / piece_pair_scores."""

import numpy as np
import pytest
import torch

from interlock.data_collection.cutting import cut
from interlock.data_collection.pairs import RELATIONS, rotate
from interlock.models.edge_embedder import (
    EdgeEmbedder,
    embed_pieces,
    embedding_score_matrix,
    piece_pair_scores,
    piece_sides,
    piece_vectors,
    rotate_piece_vectors,
)


@pytest.fixture(scope="module")
def puzzle():
    image = np.random.default_rng(0).integers(0, 256, (400, 400, 3), dtype=np.uint8)
    pieces, masks, _ = cut(image, seed=0, square=True)
    torch.manual_seed(0)
    return EdgeEmbedder().eval(), pieces, masks


def test_one_vector_per_piece_holds_all_four_sides(puzzle):
    model, pieces, masks = puzzle
    vectors = piece_vectors(model, pieces, masks)
    assert vectors.shape == (len(pieces), 4 * 2 * model.dim)
    assert torch.equal(piece_sides(vectors), embed_pieces(model, pieces, masks))


def test_rotating_the_vector_matches_rotating_the_piece(puzzle):
    model, pieces, masks = puzzle
    vectors = piece_vectors(model, pieces, masks)
    for turns in range(4):
        turned = piece_vectors(model, rotate(pieces, turns).copy(), rotate(masks, turns).copy())
        torch.testing.assert_close(rotate_piece_vectors(vectors, turns), turned, atol=1e-5, rtol=0)


def test_scores_from_piece_vectors_match_score_matrix(puzzle):
    model, pieces, masks = puzzle
    vectors = piece_vectors(model, pieces, masks)
    logits = embedding_score_matrix(model, pieces, masks, shape_mask=False)
    for relation in range(len(RELATIONS)):
        scores = piece_pair_scores(model, vectors, relation).detach().numpy()
        np.fill_diagonal(scores, -np.inf)
        np.testing.assert_allclose(scores, logits[relation], atol=1e-4)
