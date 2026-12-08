# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Native oracle. Evaluate before installing A1 overrides."""


def scatter_reference(self, dim, index, src):
    return self.scatter_(dim, index, src)
