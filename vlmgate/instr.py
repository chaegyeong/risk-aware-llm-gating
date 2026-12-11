"""지시문 텍스트 유틸 (torch 불필요)."""
import os, json, random

_HERE = os.path.dirname(os.path.abspath(__file__))
INSTRUCTION_DICT = json.load(open(os.path.join(_HERE, "..", "configs", "instruction_dict.json")))

# 조건2 '오도 지시문': 좌↔우, 직진→좌, 따라가기→좌회전
MISLEAD = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4, 6: 4, 7: 8, 8: 7, 9: 7, 10: 11, 11: 10, 12: 10, 13: 14, 14: 13, 15: 13,
           16: 17, 17: 16, 18: 16, 19: 20, 20: 19, 21: 19, 22: 24, 23: 22, 24: 22, 34: 35, 35: 34, 36: 37, 37: 36,
           38: 0, 39: 1, 40: 0, 41: 1, 42: 0, 43: 1, 44: 0, 45: 1, 46: 47, 47: 46, 48: 49, 49: 48}
TURN_IDS = set(range(0, 34)) | {46, 47, 48, 49}   # 회전/교차로/진출입 지시문 (규칙 게이트 nav-rule 용)


def instruction_text(nav_id, arg0=None, template=0, misleading=False):
    if nav_id is None or nav_id < 0:
        nav_id = 38  # "Proceed along this route."
    if misleading:
        nav_id = MISLEAD.get(nav_id, nav_id)
    cands = INSTRUCTION_DICT[str(nav_id)]
    t = cands[template % len(cands)] if template is not None else random.choice(cands)
    if "[x]" in t and arg0 is not None and arg0 == arg0:
        t = t.replace("[x]", str(int(arg0)))
    return t




# 지시문 클래스 (텍스트 오라클 대조 실험용): 0 따라가기/기타, 1 좌회전, 2 우회전, 3 직진, 4 차선 좌, 5 차선 우, 6 회전교차로/고속도로 진출입
_LEFT = {0, 2, 4, 7, 10, 13, 16, 19, 25, 26, 27}; _RIGHT = {1, 3, 5, 8, 11, 14, 17, 20, 28, 29, 30}
_STR = {6, 9, 12, 15, 18, 21, 31, 32, 33}; _LL = {34, 36}; _LR = {35, 37}; _RB = {22, 23, 24, 46, 47, 48, 49}
N_NAV_CLS = 7


def nav_class(nav_id):
    nav_id = int(nav_id)
    for c, ids in ((1, _LEFT), (2, _RIGHT), (3, _STR), (4, _LL), (5, _LR), (6, _RB)):
        if nav_id in ids:
            return c
    return 0
