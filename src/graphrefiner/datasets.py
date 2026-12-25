from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected


def _install_torch_sparse_shim() -> None:
    if "torch_sparse" in sys.modules:
        return
    mod = types.ModuleType("torch_sparse")

    class _DummyStateObj:
        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)

    mod.SparseTensor = _DummyStateObj
    mod.SparseStorage = _DummyStateObj
    sys.modules["torch_sparse"] = mod
    sys.modules["torch_sparse.tensor"] = mod
    sys.modules["torch_sparse.storage"] = mod


EVAL_TEMPLATES: Dict[str, str] = {
    "cora": "This paper belongs to the {c} research area. ",
    "citeseer": "This paper belongs to the {c} research area. ",
    "pubmed": "This medical research paper studies {c}. ",
    "arxiv": "This computer science paper belongs to the {c} research area. ",
    "wikics": "This article belongs to the {c} research area. ",
    "instagram": "{c}",
    "ele-photo": "This e-commerce product belongs to the {c} category. ",
    "history": "This book belongs to the {c} history category. ",
    "children": "This children's book belongs to the {c} category. ",
}

CLASS_METADATA: Dict[str, Tuple[List[str], List[str]]] = {
    "cora": (
        [
            "Case Based",
            "Genetic Algorithms",
            "Neural Networks",
            "Probabilistic Methods",
            "Reinforcement Learning",
            "Rule Learning",
            "Theory",
        ],
        [
            "Case-based reasoning is a research method in artificial intelligence that solves new problems by adapting solutions from previously solved similar cases and retrieval memories.",
            "Genetic algorithms are evolutionary optimization and search methods inspired by natural selection, mutation, crossover, fitness functions, and population genetics.",
            "Neural networks are connectionist machine learning models composed of layered artificial neurons, backpropagation, weights, perceptrons, recurrent or feedforward architectures.",
            "Probabilistic methods use Bayesian networks, Markov models, graphical models, density estimation, expectation maximization, and statistical inference under uncertainty.",
            "Reinforcement learning studies agents learning optimal control policies via rewards, Markov decision processes, Q-learning, temporal difference, and value iteration.",
            "Rule learning induces symbolic if-then decision rules, inductive logic programming, decision trees, and Horn clauses from labeled training examples.",
            "Computational learning theory analyzes PAC learning, VC dimension, sample complexity, generalization bounds, online learning bounds, and formal complexity theorems.",
        ],
    ),
    "citeseer": (
        [
            "Agents",
            "Machine Learning",
            "Information Retrieval",
            "Database",
            "Human Computer Interaction",
            "Artificial Intelligence",
        ],
        [
            "Multi-agent systems and autonomous software agents research focuses on negotiation, coordination, agent communication, distributed planning, and autonomous behavior.",
            "Machine learning research investigates supervised and unsupervised algorithms, neural networks, classification, clustering, boosting, support vector machines, and generalization.",
            "Information retrieval focuses on search engines, document indexing, query ranking, text mining, web retrieval, relevance feedback, and digital libraries.",
            "Database research covers relational query optimization, SQL, transaction concurrency, indexing structures, XML data management, data warehousing, and distributed storage.",
            "Human computer interaction studies user interface design, usability evaluation, interactive visualization, collaborative groupware, ergonomics, and multimodal interfaces.",
            "Artificial intelligence covers knowledge representation, automated reasoning, heuristic search, constraint satisfaction, planning, logic programming, and expert systems.",
        ],
    ),
    "pubmed": (
        [
            "Diabetes Mellitus Experimental",
            "Diabetes Mellitus Type 1",
            "Diabetes Mellitus Type 2",
        ],
        [
            "Experimental diabetes mellitus studies animal models such as streptozotocin rats, diabetic mice, laboratory assays, cellular pathology, and biochemical experiments.",
            "Type 1 diabetes mellitus is insulin-dependent juvenile autoimmune diabetes characterized by pancreatic beta-cell destruction, ketoacidosis, and exogenous insulin therapy.",
            "Type 2 diabetes mellitus is non-insulin-dependent adult-onset diabetes involving insulin resistance, obesity, metabolic syndrome, oral hypoglycemic drugs, and glycemic control.",
        ],
    ),
    "wikics": (
        [
            "Computational linguistics",
            "Databases",
            "Operating systems",
            "Computer architecture",
            "Computer security",
            "Internet protocols",
            "Computer file systems",
            "Distributed computing architecture",
            "Web technology",
            "Programming language topics",
        ],
        [
            "Computational linguistics combines linguistics and computer science for natural language processing, parsing, machine translation, speech recognition, corpora, and text analysis.",
            "Databases are structured collections of data managed by relational SQL, NoSQL, DBMS engines, indexing, transactions, schema design, and query processing.",
            "Operating systems manage computer hardware and software resources including kernels, process scheduling, virtual memory, Linux, Windows, macOS, and device drivers.",
            "Computer architecture covers CPU microarchitecture, instruction sets, pipelines, caches, memory hierarchy, registers, buses, processors, and hardware organization.",
            "Computer security covers network security, cryptography, access control, authentication, malware, vulnerabilities, exploits, firewalls, and intrusion detection.",
            "Internet protocols define standardized networking rules including TCP/IP, HTTP, DNS, routing, packet switching, sockets, Ethernet, and transport communication layers.",
            "Computer file systems organize persistent storage on disks and flash media including NTFS, ext4, FAT, directories, inodes, mounting, and metadata journaling.",
            "Distributed computing architecture coordinates networked nodes for cloud computing, grid computing, consensus, map-reduce, parallel clusters, and fault-tolerant messaging.",
            "Web technology encompasses web browsers, web servers, HTML, CSS, JavaScript, web services, APIs, content management systems, and World Wide Web applications.",
            "Programming language topics study language design, syntax, type systems, compilers, interpreters, functional and object-oriented paradigms, and runtime semantics.",
        ],
    ),
    "instagram": (
        ["Normal Users", "Commercial Users"],
        [
            " who typically shares personal moments and engages with friends and family, focusing on social connections and self-expression through photos and stories. Their primary goal is to enjoy and explore content that reflects their interests and lifestyle.",
            " who leverages the platform to promote products or services, utilizing targeted advertising and engaging content to reach potential customers. Their focus is on brand growth and customer interaction, often employing analytics to refine strategies and enhance reach.",
        ],
    ),
    "ele-photo": (
        [
            "Video Surveillance",
            "Accessories",
            "Binoculars & Scopes",
            "Video",
            "Lighting & Studio",
            "Bags & Cases",
            "Tripods & Monopods",
            "Flashes",
            "Digital Cameras",
            "Film Photography",
            "Lenses",
            "Underwater Photography",
        ],
        [
            "Video surveillance security cameras, IP CCTV monitoring systems, DVR recorders, night vision home security kits, and motion-detection surveillance gear.",
            "Camera accessories including memory cards, batteries, chargers, lens caps, filters, cables, straps, remote shutters, cleaning kits, and adapters.",
            "Binoculars, telescopes, spotting scopes, astronomical eyepieces, monoculars, and optical magnification instruments for birdwatching and stargazing.",
            "Video camcorders, digital video recording equipment, action cameras, gimbals, microphones, and videography gear for capturing motion footage.",
            "Photography lighting and studio equipment including softboxes, studio lamps, reflectors, backdrops, continuous LED panels, umbrellas, and light stands.",
            "Camera bags, protective backpacks, padded pouches, hard waterproof cases, lens cases, and shoulder slings for carrying photography gear safely.",
            "Tripods, monopods, ball heads, quick-release plates, stabilizing mounts, and camera stands providing steady blur-free support.",
            "External camera flashes, speedlights, shoe-mount strobes, flash diffusers, triggers, and portable illumination units for low-light photography.",
            "Digital cameras including DSLR bodies, mirrorless cameras, point-and-shoot compact cameras, megapixel sensors, and LCD viewfinders.",
            "Film photography cameras, 35mm analog SLR bodies, instant film packs, darkroom developing supplies, negatives, and traditional film rolls.",
            "Interchangeable camera lenses including telephoto zoom, wide-angle prime, macro lenses, aperture optics, focal length glass, and lens hoods.",
            "Underwater photography gear including waterproof camera housings, diving cases, aquatic housings, and submersible cameras for snorkeling and scuba.",
        ],
    ),
    "history": (
        [
            "World",
            "Americas",
            "Asia",
            "Military",
            "Europe",
            "Russia",
            "Africa",
            "Ancient Civilizations",
            "Middle East",
            "Historical Study & Educational Resources",
            "Australia & Oceania",
            "Arctic & Antarctica",
        ],
        [
            "World history exploring global events, international civilizations, cross-cultural eras, maritime voyages, and major historical trends across the globe.",
            "History of the Americas covering North America, United States, Canada, Latin America, Native American nations, colonial era, and American politics.",
            "Asian history covering China, Japan, India, Korea, Southeast Asia, Asian dynasties, empires, cultural traditions, and modern Asian developments.",
            "Military history examining wars, battles, World War I and II, soldiers, generals, warfare strategy, naval campaigns, weapons, and armed conflicts.",
            "European history covering Britain, France, Germany, Italy, Spain, monarchs, medieval Europe, Renaissance, revolutions, and European nations.",
            "Russian history studying Tsarist Russia, the Soviet Union, USSR, communism, Russian revolution, Cold War Moscow, and Russian emperors.",
            "African history covering African nations, civilizations, colonialism, independence movements, South Africa, Sahara, and African cultural heritage.",
            "Ancient civilizations investigating ancient Egypt, Greece, Rome, Mesopotamia, archaeology, pharaohs, classical antiquity, and early empires.",
            "Middle East history examining Islamic empires, Ottoman Empire, Persia, Israel, Palestine, Arab countries, and modern Middle Eastern geopolitics.",
            "Historical study and educational resources providing historiography, primary source archives, reference encyclopedias, teaching guides, and historical methodology.",
            "History of Australia, New Zealand, Pacific Islands, Oceania, Aboriginal heritage, and South Pacific exploration and settlement.",
            "History of the Arctic and Antarctica exploring polar expeditions, Northwest Passage, Antarctic explorers, icebergs, and polar scientific discovery.",
        ],
    ),
}

DATASET_ALIASES = {
    "photo": "ele-photo",
    "ele_photo": "ele-photo",
    "ele-photo": "ele-photo",
    "bookchild": "children",
    "books-children": "children",
    "children": "children",
    "bookhis": "history",
    "books-history": "history",
    "history": "history",
    "ogbn-arxiv": "arxiv",
    "arxiv": "arxiv",
    "cora": "cora",
    "citeseer": "citeseer",
    "pubmed": "pubmed",
    "wikics": "wikics",
    "instagram": "instagram",
}


@dataclass
class TAGDataset:
    name: str
    raw_texts: List[str]
    edge_index: torch.Tensor
    y: torch.Tensor
    num_classes: int
    class_names: List[str]
    class_descriptions: List[str]
    template: str
    train_mask: Optional[torch.Tensor] = None
    val_mask: Optional[torch.Tensor] = None
    test_mask: Optional[torch.Tensor] = None
    node_features: Optional[torch.Tensor] = None
    extra: Dict = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.raw_texts)

    def get_class_prompts(self, include_description: bool = True) -> List[str]:
        prompts = []
        for cname, desc in zip(self.class_names, self.class_descriptions):
            base = self.template.format(c=cname)
            prompts.append(f"{base}{desc}" if include_description and desc else base.strip())
        return prompts

    def get_eval_indices(self, seed: int = 42, max_nodes: Optional[int] = None) -> np.ndarray:
        if self.test_mask is not None:
            mask = self.test_mask
            if mask.ndim == 2:
                mask = mask[:, seed % mask.shape[1]]
            idx = torch.nonzero(mask.bool(), as_tuple=False).view(-1).cpu().numpy()
        else:
            idx = np.arange(self.num_nodes)
        if len(idx) == 0:
            idx = np.arange(self.num_nodes)
        if max_nodes is not None and len(idx) > max_nodes:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(idx, size=max_nodes, replace=False))
        return idx


def canonical_name(name: str) -> str:
    key = name.strip().lower()
    if key not in DATASET_ALIASES:
        raise ValueError(f"Unknown dataset '{name}'. Supported: {sorted(set(DATASET_ALIASES.values()))}")
    return DATASET_ALIASES[key]


def _clean_text(t: object) -> str:
    if t is None:
        return ""
    s = str(t).replace("\t", " ").replace("\r", " ").replace("\n", " ")
    return " ".join(s.split())


def _extract_edge_index(data, num_nodes: int) -> torch.Tensor:
    ei = getattr(data, "edge_index", None)
    if ei is None and hasattr(data, "adj_t") and data.adj_t is not None:
        st = getattr(data.adj_t, "storage", None)
        if st is not None and hasattr(st, "_row") and hasattr(st, "_col"):
            ei = torch.stack([st._row, st._col], dim=0)
    if ei is None:
        raise ValueError("Dataset object has neither edge_index nor extractable adj_t")
    ei = ei.long().cpu()
    ei, _ = remove_self_loops(ei)
    ei = to_undirected(ei, num_nodes=num_nodes)
    ei = coalesce(ei, num_nodes=num_nodes)
    return ei


def _resolve_existing(candidates: List[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def load_tag_dataset(name: str, data_root: str | Path = "data") -> TAGDataset:
    _install_torch_sparse_shim()
    cname = canonical_name(name)
    root = Path(data_root)

    if cname == "children":
        pt_path = _resolve_existing(
            [root / "books" / "bookchild" / "processed_data.pt", root / "tag" / "bookchild" / "processed_data.pt"]
        )
        txt_path = pt_path.parent / "raw_texts.pt"
        cat_path = pt_path.parent / "categories.csv"
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        raw_texts = [_clean_text(t) for t in torch.load(txt_path, map_location="cpu", weights_only=False)]
        cats_df = pd.read_csv(cat_path)
        class_names = [str(x) for x in cats_df.iloc[:, -1].tolist()]
        class_descs = [
            f"Children's literature and youth books centered on {c.lower()}, stories, illustrations, and educational reading."
            for c in class_names
        ]
    else:
        file_map = {
            "cora": "cora/processed_data.pt",
            "citeseer": "citeseer/processed_data.pt",
            "wikics": "wikics/processed_data.pt",
            "instagram": "instagram/processed_data.pt",
            "ele-photo": "photo/processed_data.pt",
            "pubmed": "pubmed/processed_data.pt",
            "history": "history/processed_data.pt",
            "arxiv": "ogbn-arxiv/processed_data.pt",
        }
        rel = file_map[cname]
        pt_path = _resolve_existing([root / "benchmarks" / rel, root / rel])
        data = torch.load(pt_path, map_location="cpu", weights_only=False)

        if hasattr(data, "raw_texts") and data.raw_texts is not None:
            raw_texts = [_clean_text(t) for t in data.raw_texts]
        elif hasattr(data, "title") and hasattr(data, "abs"):
            raw_texts = [_clean_text(f"{t}. {a}") for t, a in zip(data.title, data.abs)]
        else:
            raise ValueError(f"Could not locate node texts in {pt_path}")

        if cname == "arxiv":
            raw_lbls = getattr(data, "label_texts", None)
            if raw_lbls is not None:
                class_names = [str(x) for x in raw_lbls]
            else:
                class_names = [f"cs.class_{i}" for i in range(int(data.y.max()) + 1)]
            class_descs = [
                f"Computer science research papers published on arXiv in the subfield of {c}."
                for c in class_names
            ]
        else:
            class_names, class_descs = CLASS_METADATA[cname]

    y = data.y.view(-1).long().cpu()
    num_nodes = len(raw_texts)
    edge_index = _extract_edge_index(data, num_nodes=num_nodes)
    num_classes = int(max(int(y.max().item()) + 1, len(class_names)))

    train_mask = getattr(data, "train_mask", None)
    val_mask = getattr(data, "val_mask", None)
    test_mask = getattr(data, "test_mask", None)
    node_x = getattr(data, "x", None)
    if isinstance(node_x, torch.Tensor):
        node_x = node_x.float().cpu()
    else:
        node_x = None

    return TAGDataset(
        name=cname,
        raw_texts=raw_texts,
        edge_index=edge_index,
        y=y,
        num_classes=num_classes,
        class_names=class_names[:num_classes],
        class_descriptions=class_descs[:num_classes],
        template=EVAL_TEMPLATES[cname],
        train_mask=train_mask.cpu() if isinstance(train_mask, torch.Tensor) else None,
        val_mask=val_mask.cpu() if isinstance(val_mask, torch.Tensor) else None,
        test_mask=test_mask.cpu() if isinstance(test_mask, torch.Tensor) else None,
        node_features=node_x,
    )


def sample_link_prediction_split(
    edge_index: torch.Tensor,
    num_nodes: int,
    seed: int = 42,
    num_test_pos: int = 2000,
    max_shots: int = 5,
) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()
    mask_upper = src < dst
    undir_edges = np.stack([src[mask_upper], dst[mask_upper]], axis=1)
    edge_set = set(map(tuple, undir_edges.tolist()))

    n_undir = len(undir_edges)
    n_test = min(num_test_pos, max(200, int(0.10 * n_undir)))
    n_train_pool = min(max_shots * 4, max(20, int(0.02 * n_undir)))
    perm = rng.permutation(n_undir)

    test_pos = undir_edges[perm[:n_test]]
    train_pos = undir_edges[perm[n_test : n_test + n_train_pool]]
    keep_edges = undir_edges[perm[n_test + n_train_pool :]]

    mp_src = np.concatenate([keep_edges[:, 0], keep_edges[:, 1]])
    mp_dst = np.concatenate([keep_edges[:, 1], keep_edges[:, 0]])
    mp_edge_index = torch.tensor(np.stack([mp_src, mp_dst], axis=0), dtype=torch.long)

    total_neg = n_test + n_train_pool
    negs = []
    seen_neg = set()
    while len(negs) < total_neg:
        u = rng.integers(0, num_nodes, size=total_neg * 2)
        v = rng.integers(0, num_nodes, size=total_neg * 2)
        for a, b in zip(u.tolist(), v.tolist()):
            if a == b:
                continue
            pair = (a, b) if a < b else (b, a)
            if pair not in edge_set and pair not in seen_neg:
                seen_neg.add(pair)
                negs.append(pair)
                if len(negs) >= total_neg:
                    break

    negs = np.array(negs, dtype=np.int64)
    test_neg = negs[:n_test]
    train_neg = negs[n_test:]

    return {
        "mp_edge_index": mp_edge_index,
        "test_pos": torch.tensor(test_pos, dtype=torch.long),
        "test_neg": torch.tensor(test_neg, dtype=torch.long),
        "train_pos": torch.tensor(train_pos, dtype=torch.long),
        "train_neg": torch.tensor(train_neg, dtype=torch.long),
    }
