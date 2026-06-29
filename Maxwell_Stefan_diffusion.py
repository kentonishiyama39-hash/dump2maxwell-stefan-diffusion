#!/usr/bin/env python
import numpy as np
import pandas as pd
import argparse
import re
import os
import subprocess as sp
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import psutil
import gc

"""
1ステップ＝1ps
水分子で1ユニット、ガラスの四面体で1ユニット
自己拡散係数
オンザガー係数
Derkenの式の拡散係数
Maxwell-stefan拡散係数
時間窓を取る(デフォルトで0から)
"""


par = argparse.ArgumentParser(description="test")
par.add_argument('trjfiles', nargs="+")
par.add_argument('-tau', '--tau', default=None,
                 help="Window width [steps]. (Default: full)")
par.add_argument('-tau_shift', '--tau_shift', default=None,
                 help="Window shift [steps]. (Default: none)")
args = par.parse_args()

NA = 6.02214076 * 1e23

MASS = {}
MASS["Si"] = 28.085 / NA
MASS["Al"] = 26.981 / NA
MASS["Ca"] = 40.078 / NA
MASS["Na"] = 22.990 / NA
MASS["O"] = 16.000 / NA
MASS["H"] = 1.008 / NA

CUTOFF = {
    "Si-O": 2.3,
    "B-O": 2.3,
    "Al-O": 2.4,
    "Zr-O": 2.8,
    "H-O": 1.3
}


def check_mem(tag=""):
    pid = os.getpid()
    py = psutil.Process(pid)
    memory_use = py.memory_info().rss / 1024 / 1024  # MB単位
    print(f"[{tag}] Usage: {memory_use:.2f} MB")


# class Get_data_trj_in_Gel():
#     def __init__(self, trjfile):
#         self.basename = ".".join(trjfile.split(".")[:-1])
#         # with open(trjfile, 'r') as f:
#         #     self.total_steps = sum(1 for line in f if "TIMESTEP" in line)
#         self._file = open(trjfile)
#         for _ in range(4):
#             atoms = self._file.readline()
#         self.atoms = int(atoms)
#         for _ in range(5):
#             self.items = self._file.readline().split()[2:]
#         self._file.seek(0)

#     def __iter__(self):
#         return self

#     def __next__(self):
#         for _ in range(5):
#             if not self._file.readline():  # ファイルの終端に達した場合
#                 self._file.close()
#                 raise StopIteration
#             # 現在のステップの格子ベクトルを読み込む
#         Lat_lines = []
#         for _ in range(3):
#             line = self._file.readline().split()
#             Lat_lines.append(line)
#         self._file.readline()  # "ATOMS"行をスキップ
#         # 現在のステップの原子データブロックを読み込む
#         data_block = np.loadtxt(self._file, max_rows=self.atoms, dtype=object)
#         # データブロックが空ならファイルの終端
#         if data_block.size == 0:
#             self._file.close()
#             raise StopIteration
#         Lat = np.array(Lat_lines, dtype=float)
#         data = data_block
#         u_elem = np.unique(data[:, self.items.index("element")])
#         return Lat, data, u_elem, self.items

#     def get_data_firststep(self, trjfile):
#         loop = (self.atoms + 9)
#         trjpath = f"{trjfile}"
#         com = f"head -n {loop} {trjpath}".split()
#         o = sp.run(com, stdout=sp.PIPE, stderr=sp.PIPE)
#         out = o.stdout.decode() + o.stderr.decode()
#         lines = out.splitlines()
#         sliced_lines = lines[5:8]
#         L = [line.split() for line in sliced_lines]
#         firststep_Lat = np.array(L, dtype=float)
#         sliced_lines = lines[9:]
#         firststep_data = np.loadtxt(sliced_lines, dtype=object)
#         firststep_u_elem = np.unique(
#             firststep_data[:, self.items.index("element")])
#         return firststep_Lat, firststep_data, firststep_u_elem, self.items

#     def get_data_laststep(self, trjfile):
#         loop = (self.atoms + 9)
#         trjpath = f"{trjfile}"
#         com = f"tail -n {loop} {trjpath}".split()
#         o = sp.run(com, stdout=sp.PIPE, stderr=sp.PIPE)
#         out = o.stdout.decode() + o.stderr.decode()
#         lines = out.splitlines()
#         sliced_lines = lines[5:8]
#         L = [line.split() for line in sliced_lines]
#         laststep_Lat = np.array(L, dtype=float)
#         sliced_lines = lines[9:]
#         laststep_data = np.loadtxt(sliced_lines, dtype=object)
#         laststep_u_elem = np.unique(
#             laststep_data[:, self.items.index("element")])
#         return laststep_Lat, laststep_data, laststep_u_elem, self.items

class Get_data_trj_in_Gel():
    def __init__(self, trjfile):
        self.basename = ".".join(trjfile.split(".")[:-1])
        self._file = open(trjfile)

        # ヘッダー読み飛ばし
        for _ in range(4):
            atoms = self._file.readline()
        self.atoms = int(atoms)

        # --- 必要な列の位置を特定する ---
        self.usecols = []  # 読む列の番号
        self.items = []    # 読む列の名前

        for _ in range(5):
            line = self._file.readline()
            if "ITEM: ATOMS" in line:
                all_items = line.split()[2:]
                # 必要な列だけをターゲットにする
                targets = ["element", "type", "x", "y", "z"]

                for i, item in enumerate(all_items):
                    if item in targets:
                        self.usecols.append(i)
                        self.items.append(item)
                break

        # もしターゲットが見つからなかった場合の安全策（最低限x,y,z）
        if not self.usecols:
            for i, item in enumerate(all_items):
                if item in ["x", "y", "z"]:
                    self.usecols.append(i)
                    self.items.append(item)

        self._file.seek(0)

    def __iter__(self):
        return self

    def __next__(self):
        # ファイル終端チェック
        line = self._file.readline()
        if not line:
            self._file.close()
            raise StopIteration

        self._file.readline()  # Timestep val
        self._file.readline()  # ITEM: NUMBER OF ATOMS
        self._file.readline()  # Atoms val
        self._file.readline()  # ITEM: BOX BOUNDS

        # 格子ベクトル
        Lat_lines = []
        for _ in range(3):
            Lat_lines.append(self._file.readline().split())
        Lat = np.array(Lat_lines, dtype=float)

        self._file.readline()  # ITEM: ATOMS行スキップ

        # ★★★ 修正の核心 ★★★
        # 1. usecols=self.usecols : 必要な列しかメモリに入れない
        # 2. dtype=str : object型を使わず、NumPyの文字列型を使う
        #    これにより、メモリが「ひとかたまり」になり、解放時にゴミが残らない
        try:
            data_block = np.loadtxt(
                self._file,
                max_rows=self.atoms,
                dtype=str,   # <--- objectからstrに変更 (超重要)
                usecols=self.usecols  # <--- usecolsを追加 (超重要)
            )
        except Exception:
            self._file.close()
            raise StopIteration

        if data_block.size == 0:
            self._file.close()
            raise StopIteration

        # 元素リストの取得
        u_elem = np.array([])
        if "element" in self.items:
            idx = self.items.index("element")
            u_elem = np.unique(data_block[:, idx])
        elif "type" in self.items:
            idx = self.items.index("type")
            u_elem = np.unique(data_block[:, idx])

        return Lat, data_block, u_elem, self.items

    def get_data_firststep(self, trjfile):
        loop = (self.atoms + 9)
        com = f"head -n {loop} {trjfile}".split()
        o = sp.run(com, stdout=sp.PIPE, stderr=sp.PIPE)
        lines = (o.stdout.decode() + o.stderr.decode()).splitlines()
        L = [line.split() for line in lines[5:8]]
        Lat = np.array(L, dtype=float)

        # ここも同様に修正
        data_lines = lines[9:]
        data = np.loadtxt(data_lines, dtype=str, usecols=self.usecols)

        # itemsとu_elemの整合性を取る
        u_elem = np.array([])
        if "element" in self.items:
            idx = self.items.index("element")
            u_elem = np.unique(data[:, idx])

        return Lat, data, u_elem, self.items

    def get_data_laststep(self, trjfile):
        loop = (self.atoms + 9)
        com = f"tail -n {loop} {trjfile}".split()
        o = sp.run(com, stdout=sp.PIPE, stderr=sp.PIPE)
        lines = (o.stdout.decode() + o.stderr.decode()).splitlines()

        start_idx = 0
        for i, line in enumerate(lines):
            if "ITEM: BOX BOUNDS" in line:
                start_idx = i
                break
        L = [line.split() for line in lines[start_idx+1: start_idx+4]]
        Lat = np.array(L, dtype=float)

        data_lines = lines[start_idx+5:]
        data = np.loadtxt(data_lines, dtype=str, usecols=self.usecols)

        u_elem = np.array([])
        if "element" in self.items:
            idx = self.items.index("element")
            u_elem = np.unique(data[:, idx])

        return Lat, data, u_elem, self.items


class Classify_O_onestep():
    def __init__(self, u_elem, items):
        self.u_elem = u_elem
        self.items = items
        self.cutoff = CUTOFF
        self.H2O_group = {"H2O": [],
                          "OH": [],
                          "H3O": []}

    def calculate_bondlist(self):
        x, z = self.items.index("x"), self.items.index("z") + 1
        self.bond_list = {idx: [] for idx in range(self.data.shape[0])}
        L = self.L[:, 1] - self.L[:, 0]
        o_idx_global = np.where(
            self.data[:, self.items.index("element")] == "O")[0]
        o_xyz_unwrapped = self.data[o_idx_global, x:z].astype(float)
        o_xyz = (o_xyz_unwrapped - self.L[:, 0]) % L
        for pair, cutoff in self.cutoff.items():
            e1, e2 = pair.split("-")
            e1_idx_global = np.where(
                self.data[:, self.items.index("element")] == e1)[0]
            e1_xyz_unwrapped = self.data[e1_idx_global, x:z].astype(float)
            e1_xyz = (e1_xyz_unwrapped - self.L[:, 0]) % L
            if e2 != "O":
                e2_idx_global = np.where(
                    self.data[:, self.items.index("element")] == e2)[0]
                e2_xyz_unwrapped = self.data[e2_idx_global, x:z].astype(float)
                e2_xyz = (e2_xyz_unwrapped - self.L[:, 0]) % L
            else:
                e2_idx_global = o_idx_global
                e2_xyz = o_xyz

            if len(e1_xyz) > len(e2_xyz):
                # e1とe2を入れ替えて、e1が常に少数派になるようにする
                query_xyz, tree_xyz = e2_xyz, e1_xyz
                query_indices, tree_indices = e2_idx_global, e1_idx_global
            else:
                query_xyz, tree_xyz = e1_xyz, e2_xyz
                query_indices, tree_indices = e1_idx_global, e2_idx_global

            tree = cKDTree(tree_xyz, boxsize=L)
            # 2. query_xyzの各原子から半径cutoff内にいるtree_xyzの原子を検索
            nearby_indices_list = tree.query_ball_point(query_xyz, r=cutoff)
            # 3. 見つかったペアをbond_listに登録
            for i, nearby_local_indices in enumerate(nearby_indices_list):
                # クエリ原子の全体インデックスを取得
                atom1_global_idx = query_indices[i]
                for j in nearby_local_indices:
                    # 見つかった近傍原子の全体インデックスを取得
                    atom2_global_idx = tree_indices[j]
                    # 同じ原子同士が結合するのを防ぐ
                    if atom1_global_idx == atom2_global_idx:
                        continue
                    self.bond_list[atom1_global_idx].append(atom2_global_idx)
                    # cKDTreeではペアの片方しか見つからないので、逆方向も登録
                    self.bond_list[atom2_global_idx].append(atom1_global_idx)

    def classify_O(self):
        O_bond_dic = {}
        o_idx = np.where(self.data[:, self.items.index("element")] == "O")[0]
        o_idx = o_idx
        for idx in o_idx:
            bond_elem = []
            for bonded_idx in self.bond_list.get(idx, []):
                elem = self.data[bonded_idx, self.items.index("element")]
                bond_elem.append(elem)
                bond_elem = sorted(bond_elem)
            O_bond_dic[f"{idx}"] = bond_elem
        for o_id, bond_elems in O_bond_dic.items():
            if bond_elems == ['H', 'H']:
                self.H2O_group["H2O"].append(int(o_id))
            elif bond_elems == ['H']:
                self.H2O_group["OH"].append(int(o_id))
            elif bond_elems == ['H', 'H', 'H']:
                self.H2O_group["H3O"].append(int(o_id))

    def find_H2O_onestep(self, Lattice, data):
        self.L = Lattice
        self.data = data
        self.calculate_bondlist()
        self.classify_O()
        return self.H2O_group


def Calc_Rho_Water_Content(lmptrj_path):
    p_main = Get_data_trj_in_Gel(lmptrj_path)
    basename = p_main.basename
    # laststepから密度、含水率を計算
    laststep_Lat, laststep_data, u_elem, items = p_main.get_data_laststep(
        lmptrj_path)
    q = Classify_O_onestep(u_elem, items)
    laststep_water_dic = q.find_H2O_onestep(laststep_Lat, laststep_data)
    basic_data = {}
    fmt = r'.*wc(.*?)_rho(\d+(\.\d+)?)*'
    results = re.match(fmt, basename)
    initial_wc = 0.0  # 初期値を設定
    initial_rho = 0.0  # 初期値を設定
    if results:
        initial_wc = float(results.group(1)) * 100
        initial_rho = float(results.group(2))

    L = laststep_Lat[:, 1] - laststep_Lat[:, 0]
    volume = np.prod(L)
    gross_weight = 0
    comp_weight = {}
    atoms = 0
    for elem, mass in MASS.items():
        count = np.count_nonzero(
            laststep_data[:, items.index("element")] == elem)
        comp_weight[elem] = count * mass
        gross_weight += comp_weight[elem]
        atoms += count
    if not atoms == laststep_data.shape[0]:
        print("Error: Atom count mismatch. ")
        return
    rho = gross_weight / volume / 1e-24
    H2O_count = np.count_nonzero(laststep_water_dic["H2O"])
    H2O_weight = H2O_count * (2*MASS["H"] + MASS["O"])
    OH_count = np.count_nonzero(laststep_water_dic["OH"])
    OH_weight = OH_count * (MASS["H"] + MASS["O"])
    H3O_count = np.count_nonzero(laststep_water_dic["H3O"])
    H3O_weight = H3O_count * (3*MASS["H"] + MASS["O"])
    water_weight = H2O_weight + OH_weight + H3O_weight
    water_content = water_weight / gross_weight * 100

    basic_data['filename'] = basename
    basic_data['ini water content(wt%)'] = initial_wc
    basic_data['ini density(g/cm^3)'] = initial_rho
    basic_data['water content(wt%)'] = water_content
    basic_data['density(g/cm^3)'] = rho
    return basic_data


class Diffusion_coefficient():
    def __init__(self, lmptrj_path, tau_max, tau_shift):
        self.lmptrj_path = lmptrj_path
        self.p_main = Get_data_trj_in_Gel(lmptrj_path)
        self.basename = self.p_main.basename
        self.atoms = self.p_main.atoms
        self.tau_max = tau_max
        self.tau_shift = tau_shift
        self.data = []
        self.Lat = []
        self.dic = {"N_water": None,
                    "N_glass": None,
                    "X_water": None,
                    "X_glass": None,
                    "self_D_water": None,
                    "self_D_glass": None,
                    "Onsager_water_water": None,
                    "Onsager_glass_glass": None,
                    "Onsager_water_glass": None,
                    "Derken_diffusion": None,
                    "MS_diffusion": None}
        self.first_Lat = self.p_main.get_data_firststep(self.lmptrj_path)[0]
        self.first_data = self.p_main.get_data_firststep(self.lmptrj_path)[1]
        self.u_elem = self.p_main.get_data_firststep(self.lmptrj_path)[2]
        self.items = self.p_main.get_data_firststep(self.lmptrj_path)[3]
        # --- 水分子の特定  ---
        q_first = Classify_O_onestep(self.u_elem, self.items)
        self.firststep_water_dic = q_first.find_H2O_onestep(
            self.first_Lat, self.first_data)
        O_idx = (self.firststep_water_dic['H2O'] +
                 self.firststep_water_dic['OH'] +
                 self.firststep_water_dic['H3O'])
        # --- SiとAlの特定 ---
        elem_idx = self.items.index("element")
        Si_idx = np.where(self.first_data[:, elem_idx] == "Si")[0].tolist()
        Al_idx = np.where(self.first_data[:, elem_idx] == "Al")[0].tolist()
        self.targets = {}
        if len(O_idx) > 0:
            self.targets['Water'] = sorted(O_idx)
        if len(Si_idx) > 0:
            self.targets['Glass'] = Si_idx
        if len(Al_idx) > 0:
            self.targets['Glass'].extend(Al_idx)
            self.targets['Glass'] = sorted(self.targets['Glass'])

    def onestep_SD_self_D(self, xyz, ini_xyz):
        delta = xyz - ini_xyz
        sq_disp = np.sum(delta**2, axis=1)
        SD = np.sum(sq_disp)
        return SD

    def onestep_SD_Onsager(self, A_xyz, B_xyz, A_ini_xyz, B_ini_xyz):
        delta_A = A_xyz - A_ini_xyz
        delta_B = B_xyz - B_ini_xyz
        sum_vec_A = np.sum(delta_A, axis=0)
        sum_vec_B = np.sum(delta_B, axis=0)
        SD = np.dot(sum_vec_A, sum_vec_B)
        return SD

    def Calc_Derken(self, water_MSD, glass_MSD, output_dir):
        total_steps = len(water_MSD)
        timestep_list = np.arange(total_steps)
        tau_max = self.tau_max
        tau_shift = self.tau_shift
        if tau_max > total_steps + 1:
            tau_max = None
        if tau_shift > total_steps + 1:
            tau_shift = None
        water_MSD_ = np.array(water_MSD)
        glass_MSD_ = np.array(glass_MSD)
        idx = int(total_steps / 2)  # フィッティング開始点
        water_p = np.polyfit(timestep_list[idx:], water_MSD_[idx:], deg=1)
        water_fit_func = np.poly1d(water_p)
        water_fitted_line = water_fit_func(timestep_list[idx:])
        # 自己拡散係数 D (m^2/s)
        D_water = water_p[0] * 10**(-20) / 10**(-12) / 6
        glass_p = np.polyfit(timestep_list[idx:], glass_MSD_[idx:], deg=1)
        glass_fit_func = np.poly1d(glass_p)
        glass_fitted_line = glass_fit_func(timestep_list[idx:])
        # 自己拡散係数 D (m^2/s)
        D_glass = glass_p[0] * 10**(-20) / 10**(-12) / 6
        s = 0.75
        figsize = (8*s, 5*s)
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(timestep_list, water_MSD_, label="MSD (Water)")
        ax.plot(timestep_list[idx:], water_fitted_line,
                linestyle='--', color='red',
                label=f"D: {D_water:.2e} m^2/s")
        ax.plot(timestep_list, glass_MSD_, label="MSD (Glass)")
        ax.plot(timestep_list[idx:], glass_fitted_line,
                linestyle='--', color='blue',
                label=f"D: {D_glass:.2e} m^2/s")

        ax.set_xlabel("Time (ps)")
        ax.set_ylabel(r"MSD ($\AA^2$)")
        ax.legend()
        ax.set_title(
            f"Self Diffusion Coefficient (window:{tau_max},window shift:{tau_shift})")

        fig.tight_layout()
        outfile = f"self_D_tau{tau_max}_taushift{
            tau_shift}_{self.basename}.png"
        output_prefix = os.path.join(output_dir, outfile)
        fig.savefig(output_prefix)
        plt.close(fig)
        # モル分率計算
        Water_count = len(self.targets["Water"])
        Glass_count = len(self.targets["Glass"])
        Xwater = Water_count / (Water_count + Glass_count)
        Xglass = Glass_count / (Water_count + Glass_count)
        D_derken = Xglass * D_water + Xwater * D_glass
        print(D_derken)
        return D_water, D_glass, D_derken

    def Calc_MS_diffusion(self, MSD_ww, MSD_gg, MSD_wg, output_dir):
        N_water = len(self.targets['Water'])
        N_glass = len(self.targets['Glass'])
        N_all = N_water + N_glass
        total_steps = len(MSD_ww)
        timestep_list = np.arange(total_steps)
        tau_max = self.tau_max
        tau_shift = self.tau_shift
        if tau_max > total_steps + 1:
            tau_max = None
        if tau_shift > total_steps + 1:
            tau_shift = None
        MSD_ww_ = np.array(MSD_ww)
        MSD_gg_ = np.array(MSD_gg)
        MSD_wg_ = np.array(MSD_wg)
        idx = int(total_steps / 2)  # フィッティング開始点
        ww_p = np.polyfit(timestep_list[idx:], MSD_ww_[idx:], deg=1)
        ww_fit_func = np.poly1d(ww_p)
        ww_fitted_line = ww_fit_func(timestep_list[idx:])

        onsager_ww = ww_p[0] * 10**(-20) / 10**(-12) / 6 / N_all
        gg_p = np.polyfit(timestep_list[idx:], MSD_gg_[idx:], deg=1)
        gg_fit_func = np.poly1d(gg_p)
        gg_fitted_line = gg_fit_func(timestep_list[idx:])

        onsager_gg = gg_p[0] * 10**(-20) / 10**(-12) / 6 / N_all
        wg_p = np.polyfit(timestep_list[idx:], MSD_wg_[idx:], deg=1)
        wg_fit_func = np.poly1d(wg_p)
        wg_fitted_line = wg_fit_func(timestep_list[idx:])

        onsager_wg = wg_p[0] * 10**(-20) / 10**(-12) / 6 / N_all
        s = 0.75
        figsize = (8*s, 5*s)
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(timestep_list, MSD_ww_, label="MSD (Water-Water)")
        ax.plot(timestep_list[idx:], ww_fitted_line,
                linestyle='--', color='red',
                label=f"onsager_coeff: {onsager_ww:.2e} m^2/s")
        ax.plot(timestep_list, MSD_gg_, label="MSD (Glass-Glass)")
        ax.plot(timestep_list[idx:], gg_fitted_line,
                linestyle='--', color='blue',
                label=f"onsager_coeff: {onsager_gg:.2e} m^2/s")
        ax.plot(timestep_list, MSD_wg_, label="MSD (Water-Glass)")
        ax.plot(timestep_list[idx:], wg_fitted_line,
                linestyle='--', color='orange',
                label=f"onsager_coeff: {onsager_wg:.2e} m^2/s")

        ax.set_xlabel("Time (ps)")
        ax.set_ylabel(r"MSD ($\AA^2$)")
        ax.legend()
        ax.set_title(
            f"Onsager Coefficients (window:{tau_max},window shift:{tau_shift})")

        fig.tight_layout()
        outfile = f"onsager_tau{tau_max}_taushift{
            tau_shift}_{self.basename}.png"
        output_prefix = os.path.join(output_dir, outfile)
        fig.savefig(output_prefix)
        plt.close(fig)
        # モル分率計算
        Xwater = N_water / N_all
        Xglass = N_glass / N_all
        MS_D = Xglass/Xwater * onsager_ww + Xwater/Xglass * onsager_gg - 2*onsager_wg
        print(MS_D)
        return onsager_ww, onsager_gg, onsager_wg, MS_D

    def analyze_step(self, output_dir):
        active_origins = []  # 現在アクティブな原点リスト (リングバッファ)
        # --- 結果蓄積用辞書 ---
        # key: lag_time, value: [累積値, サンプル数]
        # Self diffusion: 全粒子の二乗変位の総和を貯める
        self_msd_data = {}

        # Onsager: (ΣΔr_A)・(ΣΔr_B) の値を貯める
        # A=Water, B=Water (Lambda_ww)
        # A=Glass, B=Glass (Lambda_gg)
        # A=Water, B=Glass (Lambda_wg)
        onsager_data = {}
        # PBC補正
        x, z = self.items.index("x"), self.items.index("z") + 1
        pre_all_xyz = self.first_data[:, x:z].astype(float)
        PBC = np.zeros_like(pre_all_xyz, dtype=float)
        if hasattr(self.p_main, '_file'):
            self.p_main._file.seek(0)

        for t_ps, (Lat, data, _, _) in enumerate(self.p_main):
            gc.collect()
            # if t_ps % 10 == 0:  # 10ステップ毎に表示
            #     check_mem(f"Step {t_ps} Start")
            L = Lat[:, 1] - Lat[:, 0]
            all_xyz = data[:, x:z].astype(float)
            delta_fc = (all_xyz - pre_all_xyz)/L
            PBC += - np.round(delta_fc)
            unwrapped_xyz = all_xyz + PBC * L
            pre_all_xyz = np.copy(all_xyz)

            if t_ps % self.tau_shift == 0:
                active_origins.append({
                    'start_step': t_ps,
                    'coords': unwrapped_xyz.copy()
                })
                # if t_ps % 10 == 0:
                #     check_mem(f"Step {t_ps} After Append")
            indices_to_remove = []
            now_Water = unwrapped_xyz[self.targets['Water'], :]
            now_Glass = unwrapped_xyz[self.targets['Glass'], :]
            for i, origin in enumerate(active_origins):
                lag = t_ps - origin['start_step']

                # 時間窓を超えた原点はもう不要 -> 削除リストへ
                if lag > self.tau_max:
                    indices_to_remove.append(i)
                    continue
                if lag == 0:
                    continue  # lag0は計算不要

                ini_Water = origin['coords'][self.targets['Water'], :]
                ini_Glass = origin['coords'][self.targets['Glass'], :]
                # --- Self Diffusion (MSD) ---
                sum_sq_water = self.onestep_SD_self_D(now_Water, ini_Water)
                sum_sq_glass = self.onestep_SD_self_D(now_Glass, ini_Glass)
                if lag not in self_msd_data:
                    self_msd_data[lag] = {
                        'water': 0.0, 'glass': 0.0, 'count': 0}
                self_msd_data[lag]['water'] += sum_sq_water
                self_msd_data[lag]['glass'] += sum_sq_glass
                self_msd_data[lag]['count'] += 1
                # --- Onsager Coefficients ---
                Water_water = self.onestep_SD_Onsager(
                    now_Water, now_Water, ini_Water, ini_Water)
                Glass_glass = self.onestep_SD_Onsager(
                    now_Glass, now_Glass, ini_Glass, ini_Glass)
                Water_glass = self.onestep_SD_Onsager(
                    now_Water, now_Glass, ini_Water, ini_Glass)
                if lag not in onsager_data:
                    onsager_data[lag] = {'ww': 0.0, 'gg': 0.0, 'wg': 0.0}
                onsager_data[lag]['ww'] += Water_water
                onsager_data[lag]['gg'] += Glass_glass
                onsager_data[lag]['wg'] += Water_glass
                # countはself_msd_dataと同じなので省略可

            # 古い原点を削除
            for i in sorted(indices_to_remove, reverse=True):
                del active_origins[i]
            # if t_ps % 10 == 0:
            #     check_mem(f"Step {t_ps} End")

        # --- 集計 (Averaging) ---
        # 辞書からリストへ変換 (インデックス=ラグ時間になるように整列)
        sorted_lags = sorted(self_msd_data.keys())

        avg_water_MSD = []
        avg_glass_MSD = []
        avg_L_ww = []
        avg_L_gg = []
        avg_L_wg = []

        N_water = len(self.targets['Water'])
        N_glass = len(self.targets['Glass'])

        for lag in sorted_lags:
            count = self_msd_data[lag]['count']

            # 平均二乗変位 = (二乗和の総和) / (サンプル数 * 粒子数)
            msd_w = self_msd_data[lag]['water'] / (count * N_water)
            msd_g = self_msd_data[lag]['glass'] / (count * N_glass)
            avg_water_MSD.append(msd_w)
            avg_glass_MSD.append(msd_g)
            # Onsager係数 (Λ_ij) = <...> / (6 * V * dt * ...)
            # ここではまず相関関数の生データを作るまで
            L_ww = onsager_data[lag]['ww'] / count
            L_gg = onsager_data[lag]['gg'] / count
            L_wg = onsager_data[lag]['wg'] / count
            avg_L_ww.append(L_ww)
            avg_L_gg.append(L_gg)
            avg_L_wg.append(L_wg)
        N_water = len(self.targets['Water'])
        N_glass = len(self.targets['Glass'])
        N_all = N_water + N_glass
        Xwater = N_water / N_all
        Xglass = N_glass / N_all
        D_water, D_glass, D_derken = self.Calc_Derken(
            avg_water_MSD, avg_glass_MSD, output_dir)
        onsager_ww, onsager_gg, onsager_wg, MS_D = self.Calc_MS_diffusion(
            avg_L_ww, avg_L_gg, avg_L_wg, output_dir)
        self.dic = {"N_water": N_water,
                    "N_glass": N_glass,
                    "X_water": Xwater,
                    "X_glass": Xglass,
                    "self_D_water": D_water,
                    "self_D_glass": D_glass,
                    "Onsager_water_water": onsager_ww,
                    "Onsager_glass_glass": onsager_gg,
                    "Onsager_water_glass": onsager_wg,
                    "Derken_diffusion": D_derken,
                    "MS_diffusion": MS_D}
        return self.dic


def analyze_single_trj_file(lmptrj_path, output_dir):
    """
    単一のLAMMPSトラジェクトリファイルを解析するワーカー関数。

    Args:
        lmptrj_path (str): 解析対象のトラジェクトリファイルパス。
        cutoff_dict (dict): カットオフ半径の辞書。
        output_dir (str): 出力先ディレクトリ。
    """
    if args.tau is None:
        tau_max = 10**9  # 巨大な数
    else:
        tau_max = int(args.tau)       # 時間窓の長さ (ステップ数)
    if args.tau_shift is None:
        tau_shift = 10**9  # 巨大な数（0ステップ目だけが保存される）
    else:
        tau_shift = int(args.tau_shift)       # シフト幅 (ステップ数)
    try:
        basic_data = Calc_Rho_Water_Content(lmptrj_path)
        D = Diffusion_coefficient(lmptrj_path, tau_max, tau_shift)
        dic = D.analyze_step(output_dir)
        data_dic = {**basic_data, **dic}
        return data_dic

    except Exception as e:
        print(f"Error in {lmptrj_path}: {e}")
        return None


if "__main__" == __name__:
    output_dir = "Gel_diffusion"
    os.makedirs(output_dir, exist_ok=True)
    import concurrent.futures
    import functools
    from tqdm import tqdm
    num_processes = min(os.cpu_count() or 1, 7)
    # analyze_single_trj_file関数に渡す引数のリストを作成
    print(f"Starting multiprocessing with {num_processes} processes...")
    worker_func = functools.partial(
        analyze_single_trj_file,
        output_dir=output_dir)

    results_list = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        results = executor.map(worker_func, args.trjfiles)

        for r in tqdm(results, total=len(args.trjfiles)):
            if r is not None:
                results_list.append(r)
    print("\nProcessing finished. Saving CSV...")
    if results_list:
        df = pd.DataFrame(results_list)
        if 'filename' in df.columns:
            df.set_index('filename', inplace=True)
        # CSVとして保存
        output_csv = os.path.join(
            output_dir, f"Gel_analysis_tau{args.tau}_taushift{args.tau_shift}.csv")
        df.to_csv(output_csv)
        print(f"Saved: {output_csv}")
    else:
        print("No results found.")
