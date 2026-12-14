from scipy.sparse.csgraph import dijkstra, laplacian
from sklearn.neighbors import kneighbors_graph
import numpy as np
import networkx as nx
from ricci_curvatures import Ricci_Curvature_Calculator


def _labels_to_numpy(y):
    """Labels as a 1D integer numpy array (accepts torch tensors with float or int labels)."""
    if hasattr(y, "detach"):
        y = y.detach().cpu().numpy()
    return np.asarray(y).astype(np.int64).reshape(-1)


def _knn_graph(feature_samples, k):
    """Undirected k-nearest-neighbor graph (an edge if either point is among the other's k nearest neighbors)."""
    graph_directed = kneighbors_graph(feature_samples, k, mode='connectivity', include_self=False)
    return graph_directed.maximum(graph_directed.T)


def _curvature(A, curv):
    calculator = Ricci_Curvature_Calculator(A=A)
    if curv == "Ollivier-Ricci":
        apsp = dijkstra(csgraph=A, directed=False, unweighted=True, return_predecessors=False)
        return calculator.ollivier_ricci(apsp=apsp)
    elif curv == "Approx-Ollivier-Ricci":
        return calculator.approx_ollivier_ricci()
    elif curv == "Augmented-Forman-Ricci":
        return calculator.augmented_forman_ricci()
    elif curv == "Forman-Ricci":
        return calculator.forman_ricci()
    raise ValueError("Ricci curvature notion not supported.")


class CommunityStructure:
    """
    Class to evaluate the emergence of community structure on the k-nearest neighbor graphs measured by curvature gaps, modularity, normalized cut,...

    Communities are the true classes. Any number of classes is supported: for two classes every metric reduces to the
    definition used in the paper.
    """
    def __init__(self, NN):
        """
        Initialize the Community Structure class

        Args:
            NN (torch.nn.Module): PyTorch neural network.
        """
        self.NN = NN

    def _features(self, X):
        """Per-layer features of X, computed on the model's device without gradients."""
        import torch
        try:
            X = X.to(next(self.NN.parameters()).device)
        except (StopIteration, AttributeError):
            pass
        was_training = getattr(self.NN, "training", False)
        if hasattr(self.NN, "eval"):
            self.NN.eval()
        with torch.no_grad():
            features = self.NN.features(X)
        if was_training:
            self.NN.train()
        return features

    @staticmethod
    def _communities(y):
        y = _labels_to_numpy(y)
        return [list(np.flatnonzero(y == label)) for label in np.unique(y)]

    # -------------------------------------------------------------------------------------------
    # Curvature-based measures
    # -------------------------------------------------------------------------------------------
    def ricci_curvature_distribution(self, X, y, curv, k):
        """
        Compute the distributions of Ricci curvatures for inter- and intra-community edges in the k-nearest neighbor graphs constructed from neural network features.

        Args:
            X (torch.Tensor): Input data.
            y (torch.Tensor): True labels.
            curv (str): Ricci curvature notion to use.
            k (int):  Number of neighbors in k-nearest neighbor graph.

        Raises:
            ValueError: Curvature notion not supported.

        Returns:
            List[np.ndarray]: List containing arrays of Ricci curvature values for intra-community edges of each layer.
            List[np.ndarray]: List containing arrays of Ricci curvature values for inter-community edges of each layer.
        """
        y = _labels_to_numpy(y)
        within_curvature_distributions = []
        between_curvature_distributions = []

        for feature_samples in self._features(X):
            A = _knn_graph(feature_samples, k)
            ricci_curvatures = _curvature(A, curv)

            rows, cols = A.nonzero()
            upper = rows < cols
            rows, cols = rows[upper], cols[upper]
            values = np.asarray(ricci_curvatures[rows, cols]).reshape(-1)
            same = y[rows] == y[cols]

            within_curvature_distributions.append(list(values[same]))
            between_curvature_distributions.append(list(values[~same]))

        return within_curvature_distributions, between_curvature_distributions

    def curvature_gap(self, X, y, curv, k):
        """
        Compute the curvature gap between inter- and intra-community edges in k-nearest neighbor graphs constructed from neural network features.

        Args:
            X (torch.Tensor): Input data.
            y (torch.Tensor): True labels.
            curv (str): Ricci curvature notion to use.
            k (int):  Number of neighbors in k-nearest neighbor graph.

        Returns:
            List[float]: Curvature gaps
        """
        within_curvature_distributions, between_curvature_distributions = self.ricci_curvature_distribution(X=X, y=y, curv=curv, k=k)
        # Compute mean and std for within- and between-class edges
        kappa_within = [np.mean(c) for c in within_curvature_distributions]
        sigma_within = [np.std(c) for c in within_curvature_distributions]

        kappa_between = [np.mean(c) for c in between_curvature_distributions]
        sigma_between = [np.std(c) for c in between_curvature_distributions]

        # Compute curvature gap
        curvature_gap = [
            (kappa_within[i] - kappa_between[i]) / np.sqrt(0.5 * (sigma_within[i]**2 + sigma_between[i]**2))
            for i in range(len(kappa_within))
        ]

        return curvature_gap

    def class_pair_curvature(self, X, y, curv, k):
        """
        Mean Ricci curvature of the edges between every pair of classes, per layer (multiclass extension).

        Entry [a, b] is the mean curvature of edges joining a sample of class a and a sample of class b; the diagonal
        holds intra-class means. Pairs without any edge are NaN. Entry [a, b] together with the edge counts shows which
        class pairs the network pulls apart first.

        Args:
            X (torch.Tensor): Input data.
            y (torch.Tensor): True labels.
            curv (str): Ricci curvature notion to use.
            k (int): Number of neighbors in k-nearest neighbor graph.

        Returns:
            List[np.ndarray]: For each layer, a (K, K) matrix of mean edge curvatures.
            List[np.ndarray]: For each layer, a (K, K) matrix of edge counts.
        """
        y = _labels_to_numpy(y)
        classes = np.unique(y)
        index = {c: i for i, c in enumerate(classes)}
        yi = np.array([index[c] for c in y])
        K = len(classes)

        means, counts = [], []
        for feature_samples in self._features(X):
            A = _knn_graph(feature_samples, k)
            ricci_curvatures = _curvature(A, curv)
            rows, cols = A.nonzero()
            upper = rows < cols
            rows, cols = rows[upper], cols[upper]
            values = np.asarray(ricci_curvatures[rows, cols]).reshape(-1)
            a, b = np.minimum(yi[rows], yi[cols]), np.maximum(yi[rows], yi[cols])
            total = np.zeros((K, K))
            count = np.zeros((K, K))
            np.add.at(total, (a, b), values)
            np.add.at(count, (a, b), 1)
            total = total + np.triu(total, 1).T
            count = count + np.triu(count, 1).T
            with np.errstate(invalid="ignore", divide="ignore"):
                means.append(np.where(count > 0, total / count, np.nan))
            counts.append(count)
        return means, counts

    # -------------------------------------------------------------------------------------------
    # Classical community-strength measures
    # -------------------------------------------------------------------------------------------
    def modularity(self, X, y, k):
        """
        Compute the modularity of the true class communities on k-nearest neighbor graphs constructed from the neural network features.

        Args:
            X (torch.Tensor): Input data.
            y (torch.Tensor): True labels.
            k (int): Number of neighbors in k-nearest neighbor graph.

        Returns:
            List[float]: modularity of each layer
        """
        modularities = []
        communities = self._communities(y)
        for feature_samples in self._features(X):
            G = nx.from_scipy_sparse_array(_knn_graph(feature_samples, k))
            modularities.append(nx.community.modularity(G, communities))

        return modularities

    @staticmethod
    def _multiway_normalized_cut(A, y):
        """(1/K) * sum_c cut(c, rest) / vol(c). For K = 2 this equals 0.5 * NCut(S, T) as used in the paper."""
        y = _labels_to_numpy(y)
        degrees = np.asarray(A.sum(axis=1)).reshape(-1)
        classes = np.unique(y)
        total = 0.0
        for c in classes:
            mask = y == c
            vol = degrees[mask].sum()
            internal = A[mask][:, mask].sum()
            total += (vol - internal) / vol
        return total / len(classes)

    def normalized_cut(self, X, y, k):
        """
        Compute the (multiway) normalized cut of the true class communities on k-nearest neighbor graphs constructed from the neural network feature representations.

        Args:
            X (torch.Tensor): Input data.
            y (torch.Tensor): True labels.
            k (int): Number of neighbors in the k-nearest-neighbor graph.

        Returns:
            List[float]: Normalized cut of each layer.
        """
        return [self._multiway_normalized_cut(_knn_graph(f, k), y) for f in self._features(X)]

    @staticmethod
    def _eigengap(A, K):
        """Gap lambda_K - lambda_{K-1} of the normalized Laplacian (eigenvalues sorted ascending, lambda_0 = 0).

        A large gap indicates K well-separated communities (Chung, 1997).
        """
        L = laplacian(A.astype(float), normed=True)
        eigenvalues = np.linalg.eigvalsh(L.toarray())
        return eigenvalues[K] - eigenvalues[K - 1]

    def spectral_gap(self, X, y, k):
        """
        Compute the K-th eigengap of the normalized Laplacian of the k-nearest neighbor graphs, with K the number of classes.

        Args:
            X (torch.Tensor): Input data.
            y (torch.Tensor): True labels (only used for the number of classes).
            k (int): Number of neighbors in the k-nearest-neighbor graph.

        Returns:
            List[float]: Eigengap of each layer.
        """
        K = len(np.unique(_labels_to_numpy(y)))
        return [self._eigengap(_knn_graph(f, k), K) for f in self._features(X)]

    def all_metrics(self, X, y, k, curv="Approx-Ollivier-Ricci", spectral=True):
        """
        Compute all community metrics in one pass (features, graphs and curvatures computed once per layer).

        Returns:
            dict: lists over layers for 'modularity', 'normalized_cut', 'curvature_gap', 'spectral_gap' (optional),
            and 'pair_curvature' / 'pair_counts' (lists of (K, K) arrays).
        """
        y = _labels_to_numpy(y)
        classes = np.unique(y)
        K = len(classes)
        index = {c: i for i, c in enumerate(classes)}
        yi = np.array([index[c] for c in y])
        communities = self._communities(y)

        out = {"modularity": [], "normalized_cut": [], "curvature_gap": [], "spectral_gap": [],
               "pair_curvature": [], "pair_counts": []}
        for feature_samples in self._features(X):
            A = _knn_graph(feature_samples, k)
            out["modularity"].append(nx.community.modularity(nx.from_scipy_sparse_array(A), communities))
            out["normalized_cut"].append(self._multiway_normalized_cut(A, y))
            if spectral:
                out["spectral_gap"].append(self._eigengap(A, K))

            ricci_curvatures = _curvature(A, curv)
            rows, cols = A.nonzero()
            upper = rows < cols
            rows, cols = rows[upper], cols[upper]
            values = np.asarray(ricci_curvatures[rows, cols]).reshape(-1)
            same = yi[rows] == yi[cols]
            w, b = values[same], values[~same]
            if len(w) and len(b):
                gap = (w.mean() - b.mean()) / np.sqrt(0.5 * (w.var() + b.var()))
            else:
                gap = np.nan
            out["curvature_gap"].append(gap)

            lo, hi = np.minimum(yi[rows], yi[cols]), np.maximum(yi[rows], yi[cols])
            total = np.zeros((K, K))
            count = np.zeros((K, K))
            np.add.at(total, (lo, hi), values)
            np.add.at(count, (lo, hi), 1)
            total = total + np.triu(total, 1).T
            count = count + np.triu(count, 1).T
            with np.errstate(invalid="ignore", divide="ignore"):
                out["pair_curvature"].append(np.where(count > 0, total / count, np.nan))
            out["pair_counts"].append(count)
        return out
