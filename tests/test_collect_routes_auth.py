"""
Rotas de /collect que expõem dados: todas exigem login.

Estas três eram abertas a qualquer pessoa que soubesse a URL e devolviam nomes
e contagens dos datasets e os nomes de quem contribui (ranking). O site web
repassa chamadas a elas, então um visitante sem conta as alcançaria.
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# supabase_client valida env e resolve DNS no import; o stub evita rede no teste.
_fake = types.ModuleType("src.core.supabase_client")
_fake.supabase = None
_fake.supabase_admin = None
_fake.supabase_auth = None
sys.modules.setdefault("src.core.supabase_client", _fake)

from src.api.routes import collect_routes  # noqa: E402
from src.api.routes.auth_routes import verify_token  # noqa: E402

# Rotas de /collect que PODEM ficar sem login. Qualquer rota nova que apareça
# fora desta lista precisa exigir token, senão este teste falha.
PUBLIC = {
    ("POST", "/collect/dynamic/stop"),  # só encerra a sessão de coleta da conexão
}


def _requires_login(route) -> bool:
    return any(dep.call is verify_token or getattr(dep.call, "__name__", "") == "require_admin"
               for dep in _walk(route.dependant))


def _walk(dependant):
    for dep in dependant.dependencies:
        yield dep
        yield from _walk(dep)


def test_toda_rota_de_collect_exige_login():
    abertas = []
    for route in collect_routes.router.routes:
        for method in getattr(route, "methods", ()) or ():
            if (method, route.path) in PUBLIC:
                continue
            if not _requires_login(route):
                abertas.append(f"{method} {route.path}")
    assert not abertas, f"rotas de /collect sem login: {abertas}"


def test_listagens_de_dados_exigem_token():
    por_caminho = {(m, r.path): r for r in collect_routes.router.routes for m in getattr(r, "methods", ())}
    for chave in (("GET", "/collect/datasets"), ("GET", "/collect/datasets/{dataset_id}/stats"),
                  ("GET", "/collect/ranking")):
        assert _requires_login(por_caminho[chave]), f"{chave} voltou a ficar aberta"
