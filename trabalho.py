import os
import io
import zipfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import numpy as np
from PIL import Image
from skimage import filters, morphology, measure
from skimage.morphology import skeletonize
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.spatial import KDTree
import pyvista as pv
import multiprocessing as mp

# SEÇÃO 1: CARREGAMENTO

def load_volume_from_zip(zip_path: str) -> np.ndarray:
    """
    Lê todas as fatias PNG do .zip em ordem alfabética e monta o volume
    3D (Z, Y, X) normalizado em float32 [0, 1].
    """
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {zip_path}")

    supported = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    slices = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(
            n for n in zf.namelist()
            if n.lower().endswith(supported) and not n.endswith("/")
        )
        if not names:
            raise ValueError(f"Nenhuma imagem em '{zip_path}'.")
        for name in names:
            with zf.open(name) as f:
                img = Image.open(io.BytesIO(f.read())).convert("L")
                slices.append(np.array(img, dtype=np.float32))

    vol = np.stack(slices, axis=0)
    return vol / 255.0   # normaliza para [0, 1]


# SEÇÃO 2: PRÉ-PROCESSAMENTO

def _circle_mask(H: int, W: int, margin: float = 0.04) -> np.ndarray:
    """
    Máscara booleana circular que cobre o interior do container cilíndrico
    visível nas imagens. Remove automaticamente as bordas metálicas do suporte.
    """
    cy, cx = H / 2.0, W / 2.0
    r = min(H, W) / 2.0 * (1.0 - margin)
    Y, X = np.ogrid[:H, :W]
    return ((Y - cy) ** 2 + (X - cx) ** 2) <= r ** 2


def preprocess_volume(volume: np.ndarray) -> tuple:
    """
    Pipeline de pré-processamento específica para imagens de raízes com
    fundo branco e estrutura escura (tomografia de raízes em gel/areia).

    Etapas:
    1. Inversão da intensidade
    2. Máscara circular
    3. Suavização gaussiana (sigma=0.8)
    4. Limiarização
    5. Preenchimento de buracos fatia a fatia.
    6. Re-aplica máscara circular para garantir que fill_holes não vazou.
    7. Remove objetos menores que 50 voxels.
    """
    log = []
    H, W = volume.shape[1], volume.shape[2]
    circle = _circle_mask(H, W, margin=0.04)
    log.append(f"  Shape: {volume.shape} | Máscara circular: {circle.sum():,} px/fatia")

    # Inverte: raiz escura → brilhante
    inv = 1.0 - volume

    # Suavização gaussiana (fatia a fatia é mais rápido que 3D aqui)
    smoothed = np.stack(
        [filters.gaussian(inv[z], sigma=0.8) for z in range(inv.shape[0])],
        axis=0,
    )

    # Aplica máscara circular (remove bordas e fundo fora do container)
    smoothed *= circle[np.newaxis, :, :]

    # Threshold de Otsu calculado APENAS sobre os voxels dentro do círculo.
    inside = smoothed[:, circle]
    valid = inside[inside > 0.01]
    if len(valid) == 0:
        log.append("  ERRO: nenhum pixel válido dentro do círculo!")
        return smoothed, "\n".join(log)

    thr = filters.threshold_otsu(valid)
    log.append(f"  Threshold de Otsu (dentro do círculo): {thr:.4f}")
    binary = smoothed > thr

    # 5. Fill holes e re-aplica círculo por fatia
    for z in range(binary.shape[0]):
        binary[z] = binary_fill_holes(binary[z])
        binary[z] &= circle

    # 6. Remove pequenos artefatos
    binary = morphology.remove_small_objects(binary, max_size=51)

    active = int(binary.sum())
    log.append(f"  Voxels ativos: {active:,} / {binary.size:,} ({100*active/binary.size:.3f}%)")

    return smoothed * binary.astype(np.float32), "\n".join(log)


# SEÇÃO 3: CONVERSÃO PARA PYVISTA

def volume_to_pyvista(volume: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> pv.ImageData:
    """Converte array NumPy (Z, Y, X) em pv.ImageData para uso no PyVista."""
    grid = pv.ImageData()
    grid.dimensions = (volume.shape[2], volume.shape[1], volume.shape[0])
    grid.spacing = (spacing[2], spacing[1], spacing[0])
    grid["intensity"] = volume.flatten(order="C")
    return grid


def _get_surface(volume: np.ndarray, n_iter: int = 30) -> pv.PolyData | None:
    """
    Extrai uma isosuperfície suave e nítida da raiz.
    """
    binary = volume > 0
    if binary.sum() < 200:
        return None

    # Campo escalar suave a partir da máscara binária
    field = gaussian_filter(binary.astype(np.float32), sigma=1.2)
    grid = volume_to_pyvista(field)

    try:
        surface = grid.contour([0.5], scalars="intensity")
        if surface.n_points < 200:
            return None
        # Taubin preserva volume (não encolhe como o Laplaciano)
        surface = surface.smooth_taubin(n_iter=n_iter, pass_band=0.1)
        surface = surface.decimate(0.4)
        return surface
    except Exception:
        return None


# SEÇÃO 4: VISUALIZAÇÕES 3D

def show_dvr(volume: np.ndarray, title: str = "DVR") -> None:
    """
    Direct Volume Rendering com ray casting.
    Função de opacidade manual realça as estruturas mais densas (raiz),
    mantendo o fundo transparente.
    """
    smoothed = gaussian_filter(volume, sigma=2.0)
    grid = volume_to_pyvista(smoothed)

    opacity = [0.0, 0.0, 0.1, 0.3, 0.7, 1.0]

    plotter = pv.Plotter(title=title, window_size=(900, 700))
    plotter.set_background("white")
    plotter.add_volume(
        grid, scalars="intensity",
        cmap="copper", opacity=opacity,
        shade=True, ambient=0.4, diffuse=0.6, specular=0.2,
        mapper="smart",
    )
    plotter.add_axes()
    plotter.show()


def show_isosurface(volume: np.ndarray, title: str = "Isosuperficie") -> None:
    """
    Extrai a isosuperfície via Marching Cubes sobre a máscara suavizada,
    aplica suavização de Taubin e decimação, e exibe com iluminação Phong.
    """
    surface = _get_surface(volume, n_iter=30)
    if surface is None or surface.n_points == 0:
        raise RuntimeError("Isosuperfície vazia. Verifique o pré-processamento.")

    plotter = pv.Plotter(title=title, window_size=(900, 700))
    plotter.set_background("white")
    plotter.add_mesh(surface, color="sienna", smooth_shading=True,
                     opacity=1.0, specular=0.5)
    plotter.add_axes()
    plotter.show()


def _skeleton_tubes(volume: np.ndarray, radius: float = 1.0) -> pv.PolyData:
    """
    Constrói os tubos 3D do esqueleto da raiz.

    Em vez de exibir voxels soltos, esta função conecta voxels vizinhos do
    esqueleto em linhas contínuas e as engrossa com o filtro .tube(), gerando
    uma "linha central" sólida e conectada.
    """
    skeleton = skeletonize(volume > 0)
    if skeleton.sum() == 0:
        raise RuntimeError("Esqueleto vazio. Verifique o pré-processamento.")

    # argwhere devolve (Z, Y, X); reordenamos para (X, Y, Z) a fim de alinhar
    # com a isosuperfície, que usa essa mesma convenção em volume_to_pyvista.
    coords = np.argwhere(skeleton)[:, [2, 1, 0]].astype(np.float32)

    # Conecta voxels vizinhos (face/aresta/diagonal) via árvore espacial.
    # A reordenação de eixos preserva as distâncias, então r=1.8 segue válido.
    tree = KDTree(coords)
    pairs = tree.query_pairs(r=1.8)

    lines = []
    for a, b in pairs:
        lines.extend([2, a, b])

    graph = pv.PolyData(coords)
    if lines:
        graph.lines = np.array(lines)
        return graph.tube(radius=radius)
    # fallback: sem pares, retorna pontos
    return graph


def show_skeleton(volume: np.ndarray, title: str = "Esqueleto + Isosuperficie") -> None:
    """
    Combina, numa única visualização:
    - Isosuperfície
    - Esqueleto 3D 
    """
    surface = _get_surface(volume, n_iter=30)
    if surface is None:
        raise RuntimeError("Isosuperfície vazia. Verifique o pré-processamento.")

    tubes = _skeleton_tubes(volume, radius=1.0)

    plotter = pv.Plotter(title=title, window_size=(900, 700))
    plotter.set_background("white")
    plotter.add_mesh(surface, color="peru", opacity=0.30, smooth_shading=True)
    plotter.add_mesh(tubes, color="red", smooth_shading=True)
    plotter.add_axes()
    plotter.show()


def show_split_screen(volume: np.ndarray, title: str = "Split-Screen") -> None:
    """
    Janela dividida: DVR (esquerda) e isosuperfície (direita).
    As câmeras são vinculadas com link_views() para movimentação sincronizada.
    """
    surface = _get_surface(volume, n_iter=30)
    if surface is None:
        raise RuntimeError("Isosuperfície vazia. Verifique o pré-processamento.")

    smoothed = gaussian_filter(volume, sigma=2.0)
    grid = volume_to_pyvista(smoothed)
    opacity = [0.0, 0.0, 0.1, 0.3, 0.7, 1.0]

    plotter = pv.Plotter(shape=(1, 2), title=title, window_size=(1400, 700))
    plotter.set_background("white")

    plotter.subplot(0, 0)
    plotter.add_text("DVR", font_size=12, position="upper_left")
    plotter.add_volume(grid, scalars="intensity", cmap="copper",
                       opacity=opacity, shade=True, mapper="smart")
    plotter.add_axes()

    plotter.subplot(0, 1)
    plotter.add_text("Isosuperfície", font_size=12, position="upper_left")
    plotter.add_mesh(surface, color="sienna", smooth_shading=True, specular=0.5)
    plotter.add_axes()

    plotter.link_views()
    plotter.show()


# SEÇÃO 5: MÉTRICAS MORFOLÓGICAS

def compute_all_metrics(volume: np.ndarray, voxel_spacing=(1.0, 1.0, 1.0)) -> dict:
    """
    Calcula 10 métricas morfológicas do volume processado:

    Volumétricas:
      - volume_voxels3      : contagem de voxels ativos
      - surface_area_voxels2: área da malha Marching Cubes
      - compactness         : esfericidade (1 = esfera perfeita)
      - eccentricity        : elongamento (0=esfera, →1=muito alongado)

    Esqueleto (6 métricas):
      - total_skeleton_length  : comprimento total em voxels
      - num_endpoints          : pontos de ponta/tip (grau=1)
      - num_junctions          : pontos de bifurcação (grau≥3)
      - num_branches           : estimativa de ramos (junctions+1)
      - mean_branch_length     : comprimento médio por ramo
      - branching_density      : junções / comprimento total
    """
    # O volume processado já tem o fundo zerado; voxels > 0 = raiz.
    binary = volume > 0

    if binary.sum() == 0:
        zeros = {k: 0 for k in [
            "volume_voxels3", "surface_area_voxels2", "compactness",
            "eccentricity", "total_skeleton_length", "num_endpoints",
            "num_junctions", "num_branches", "mean_branch_length_voxels",
            "branching_density",
        ]}
        return zeros

    vv = voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2]
    vol_val = float(binary.sum()) * vv

    # Área de superfície via Marching Cubes
    try:
        verts, faces, _, _ = measure.marching_cubes(
            binary.astype(float), level=0.5, spacing=voxel_spacing
        )
        area = float(measure.mesh_surface_area(verts, faces))
    except Exception:
        area = 0.0

    # Compacidade (esfericidade)
    compactness = (36.0 * np.pi * vol_val ** 2) / (area ** 3) if area > 0 else 0.0

    # Excentricidade via autovalores da covariância
    coords = np.argwhere(binary).astype(float)
    if len(coords) >= 3:
        cov = np.cov((coords - coords.mean(axis=0)).T)
        eigs = np.sort(np.linalg.eigvalsh(cov))[::-1]
        eccentricity = float(np.sqrt(max(0.0, 1.0 - eigs[-1] / eigs[0]))) if eigs[0] > 0 else 0.0
    else:
        eccentricity = 0.0

    # Esqueleto
    skeleton = skeletonize(binary)
    total_len = int(skeleton.sum())

    # Analisa grau de cada voxel do esqueleto
    skel_set = set(map(tuple, np.argwhere(skeleton)))
    offsets = [
        (dz, dy, dx)
        for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
        if not (dz == dy == dx == 0)
    ]
    endpoints = junctions = 0
    for z, y, x in skel_set:
        deg = sum(1 for dz, dy, dx in offsets if (z+dz, y+dy, x+dx) in skel_set)
        if deg == 1:
            endpoints += 1
        elif deg >= 3:
            junctions += 1

    n_branches = max(1, junctions + 1)
    mean_branch = total_len / n_branches if n_branches else 0.0
    branch_density = junctions / total_len if total_len > 0 else 0.0

    return {
        "volume_voxels3":            round(vol_val / vv),
        "surface_area_voxels2":      round(area, 2),
        "compactness":               round(compactness, 6),
        "eccentricity":              round(eccentricity, 6),
        "total_skeleton_length":     total_len,
        "num_endpoints":             endpoints,
        "num_junctions":             junctions,
        "num_branches":              n_branches,
        "mean_branch_length_voxels": round(mean_branch, 2),
        "branching_density":         round(branch_density, 6),
    }


def format_metrics_report(name: str, m: dict) -> str:
    return "\n".join([
        f"{'='*50}",
        f"  Métricas — Raiz {name}",
        f"{'='*50}",
        f"  Volume               : {m['volume_voxels3']:>10,} voxels³",
        f"  Área de Superfície   : {m['surface_area_voxels2']:>10.2f} voxels²",
        f"  Compacidade          : {m['compactness']:>10.6f}",
        f"  Excentricidade       : {m['eccentricity']:>10.6f}",
        f"{'─'*50}",
        f"  [Esqueleto]",
        f"  Comprimento total    : {m['total_skeleton_length']:>10,} voxels",
        f"  Endpoints (tips)     : {m['num_endpoints']:>10,}",
        f"  Bifurcações          : {m['num_junctions']:>10,}",
        f"  Número de ramos      : {m['num_branches']:>10,}",
        f"  Comp. médio ramos    : {m['mean_branch_length_voxels']:>10.2f} voxels",
        f"  Dens. bifurcação     : {m['branching_density']:>10.6f}",
        f"{'='*50}",
    ])


# SEÇÃO 6: INTERFACE GRÁFICA (TKINTER)

DEFAULT_ZIPS = {"b0207": "b0207.zip", "b0309": "b0309.zip"}


class RootAnalyzerGUI:
    def __init__(self, master: tk.Tk):
        self.master = master
        self.master.title("Analisador de Raízes 3D")
        self.master.resizable(False, False)
        self._volumes: dict = {}
        self._raw: dict = {}
        self._selected = tk.StringVar(value="b0207")
        self._zip_paths: dict = dict(DEFAULT_ZIPS)
        self._build_ui()

    def _build_ui(self):
        P = dict(padx=8, pady=4)

        f1 = ttk.LabelFrame(self.master, text="1. Selecionar Raiz")
        f1.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))
        for name in DEFAULT_ZIPS:
            ttk.Radiobutton(f1, text=name, variable=self._selected, value=name).pack(side="left", **P)

        f2 = ttk.LabelFrame(self.master, text="2. Arquivo .zip")
        f2.grid(row=1, column=0, sticky="ew", padx=12, pady=4)
        self._path_var = tk.StringVar(value=DEFAULT_ZIPS["b0207"])
        ttk.Entry(f2, textvariable=self._path_var, width=40).pack(side="left", **P)
        ttk.Button(f2, text="Procurar…", command=self._browse).pack(side="left", **P)
        self._selected.trace_add("write", lambda *_: self._path_var.set(
            self._zip_paths.get(self._selected.get(), "")))

        f3 = ttk.LabelFrame(self.master, text="3. Carregar e Pré-processar")
        f3.grid(row=2, column=0, sticky="ew", padx=12, pady=4)
        ttk.Button(f3, text="Carregar Volume", command=self._load).pack(side="left", **P)
        ttk.Button(f3, text="Pré-processar",   command=self._preprocess).pack(side="left", **P)
        self._status = tk.StringVar(value="Aguardando…")
        ttk.Label(f3, textvariable=self._status, foreground="gray").pack(side="left", **P)

        f4 = ttk.LabelFrame(self.master, text="4. Visualizações 3D")
        f4.grid(row=3, column=0, sticky="ew", padx=12, pady=4)
        for lbl, cmd in [("DVR", self._show_dvr), ("Isosuperfície", self._show_iso),
                          ("Esqueleto", self._show_skel), ("Split-Screen", self._show_split)]:
            ttk.Button(f4, text=lbl, command=cmd).pack(side="left", **P)

        f5 = ttk.LabelFrame(self.master, text="5. Métricas Morfológicas")
        f5.grid(row=4, column=0, sticky="ew", padx=12, pady=4)
        ttk.Button(f5, text="Calcular Métricas", command=self._metrics).pack(side="left", **P)
        ttk.Button(f5, text="Comparar Raízes",   command=self._compare).pack(side="left", **P)

        f6 = ttk.LabelFrame(self.master, text="Log / Diagnóstico")
        f6.grid(row=5, column=0, sticky="nsew", padx=12, pady=(4, 12))
        self._log = scrolledtext.ScrolledText(
            f6, width=64, height=16, state="disabled", font=("Courier", 9))
        self._log.pack(fill="both", expand=True, padx=4, pady=4)

    # ── helpers ──────────────────────────────────────────────────────────

    def _browse(self):
        p = filedialog.askopenfilename(
            title="Selecionar .zip", filetypes=[("ZIP", "*.zip"), ("Todos", "*.*")])
        if p:
            name = self._selected.get()
            self._zip_paths[name] = p
            self._path_var.set(p)

    def _write(self, msg: str):
        def _do():
            self._log.config(state="normal")
            self._log.insert("end", msg + "\n")
            self._log.see("end")
            self._log.config(state="disabled")
        self.master.after(0, _do)

    def _setstatus(self, msg: str):
        self.master.after(0, lambda: self._status.set(msg))

    def _run(self, fn, *args):
        threading.Thread(target=fn, args=args, daemon=True).start()

    def _need(self, name: str) -> bool:
        if name not in self._volumes:
            messagebox.showwarning("Aviso", f"Carregue e pré-processe '{name}' primeiro.")
            return False
        return True

    # ── ações ────────────────────────────────────────────────────────────

    def _load(self):
        name, path = self._selected.get(), self._path_var.get()
        def task():
            self._setstatus(f"Carregando {name}…")
            self._write(f"[{name}] Carregando: {path}")
            try:
                raw = load_volume_from_zip(path)
                self._raw[name] = raw
                self._write(
                    f"[{name}] OK — shape={raw.shape} | "
                    f"min={raw.min():.3f}  mean={raw.mean():.3f}  max={raw.max():.3f}")
                self._setstatus(f"{name} carregado.")
            except Exception as e:
                self._write(f"[ERRO] {e}")
                self._setstatus("Erro.")
                messagebox.showerror("Erro", str(e))
        self._run(task)

    def _preprocess(self):
        name = self._selected.get()
        if name not in self._raw:
            messagebox.showwarning("Aviso", f"Carregue '{name}' primeiro.")
            return
        def task():
            self._setstatus(f"Pré-processando {name}…")
            self._write(f"[{name}] Iniciando pré-processamento…")
            try:
                vol, diag = preprocess_volume(self._raw[name])
                self._volumes[name] = vol
                self._write(f"[{name}] Diagnóstico:\n{diag}")
                if vol.max() == 0:
                    self._write(f"[{name}] ⚠ Volume zerado! Contate o suporte.")
                else:
                    self._write(f"[{name}] ✓ Pré-processamento concluído.")
                self._setstatus(f"{name} pronto.")
            except Exception as e:
                self._write(f"[ERRO] {e}")
                self._setstatus("Erro.")
                messagebox.showerror("Erro", str(e))
        self._run(task)


    def _show_dvr(self):
        name = self._selected.get()
        vol = self._volumes.get(name) if name in self._volumes else self._raw.get(name)
        if vol is None:
            messagebox.showwarning("Aviso", f"Carregue '{name}' primeiro.")
            return
        label = "processado" if name in self._volumes else "raw"
        self._write(f"[{name}] DVR ({label})…")
        p = mp.Process(target=show_dvr, args=(vol, f"DVR - {name} ({label})"))
        p.start()

    def _show_iso(self):
        name = self._selected.get()
        if not self._need(name): return
        p = mp.Process(target=show_isosurface, args=(self._volumes[name], f"Isosuperficie - {name}"))
        p.start()

    def _show_skel(self):
        name = self._selected.get()
        if not self._need(name): return
        self._write(f"[{name}] Esqueleto (pode levar ~1 min)…")
        p = mp.Process(target=show_skeleton, args=(self._volumes[name], f"Esqueleto - {name}"))
        p.start()

    def _show_split(self):
        name = self._selected.get()
        if not self._need(name): return
        p = mp.Process(target=show_split_screen, args=(self._volumes[name], f"Split-Screen - {name}"))
        p.start()

    def _metrics(self):
        name = self._selected.get()
        if not self._need(name): return
        def task():
            self._setstatus(f"Calculando métricas de {name}…")
            self._write(f"[{name}] Calculando métricas…")
            try:
                m = compute_all_metrics(self._volumes[name])
                self._write(format_metrics_report(name, m))
                self._setstatus("Métricas calculadas.")
            except Exception as e:
                self._write(f"[ERRO] {e}"); messagebox.showerror("Erro", str(e))
        self._run(task)

    def _compare(self):
        missing = [n for n in DEFAULT_ZIPS if n not in self._volumes]
        if missing:
            messagebox.showwarning("Aviso", f"Processe também: {', '.join(missing)}")
            return
        def task():
            self._setstatus("Comparando raízes…")
            results = {n: compute_all_metrics(self._volumes[n]) for n in DEFAULT_ZIPS}
            names = list(DEFAULT_ZIPS.keys())
            keys = list(results[names[0]].keys())
            W = 18
            lines = ["", "="*52, "  COMPARAÇÃO ENTRE RAÍZES", "="*52,
                     f"{'Métrica':<28}" + "".join(f"{n:>{W}}" for n in names),
                     "─"*(28 + W*len(names))]
            for k in keys:
                lines.append(f"{k:<28}" + "".join(f"{str(results[n][k]):>{W}}" for n in names))
            lines += ["="*52, ""]
            for line in lines: self._write(line)
            self._setstatus("Comparação concluída.")
        self._run(task)


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    root = tk.Tk()
    RootAnalyzerGUI(root)
    root.mainloop()