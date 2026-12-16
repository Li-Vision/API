import os
import socket
from urllib.parse import urlparse
from supabase import create_client, Client, ClientOptions
from dotenv import load_dotenv

# Carrega as variáveis do .env file
load_dotenv()

# .strip() é essencial: valor colado no painel do Render costuma vir com espaço
# ou \n no fim, e o hostname resultante não resolve ([Errno -2]).
url: str = os.getenv("SUPABASE_URL", "").strip()
key: str = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()

# Sem validação, o client é criado mesmo com config inválida e só falha no
# primeiro request — com um erro de DNS que chega ao usuário como
# "credenciais inválidas". Falhar aqui deixa a causa real óbvia no boot.
if not url or not url.startswith("https://"):
    raise RuntimeError(
        "SUPABASE_URL ausente ou inválida — configure a variável de ambiente "
        f"(valor atual: {url!r})"
    )
if not key:
    raise RuntimeError("SUPABASE_SERVICE_ROLE_KEY ausente — configure a variável de ambiente")

# Uma URL com typo passa nas checagens acima mas quebra em toda chamada com
# "[Errno -2] Name or service not known". Resolver o host no boot transforma
# isso numa falha imediata e nomeada, em vez de erro de login para o usuário.
_hostname = urlparse(url).hostname or ""
try:
    socket.gethostbyname(_hostname)
except socket.gaierror as exc:
    raise RuntimeError(
        f"SUPABASE_URL aponta para um host que não resolve: {_hostname!r} ({exc}). "
        "Verifique se a URL está correta e se o projeto Supabase não foi pausado ou removido."
    ) from exc

# Client de dados: usado em todo o backend, sempre com a service role.
# NUNCA chamar auth.sign_up / sign_in / refresh_session nele: o supabase-py troca
# o header Authorization pelo token do usuário logado, e a partir daí todas as
# queries passam a ser barradas pelo RLS (erro 42501).
supabase: Client = create_client(url, key)

# Mesmo papel do client acima (service role), usado em perfis e storage.
supabase_admin: Client = create_client(url, key)

# Client exclusivo para login, cadastro, refresh e reset de senha. A sessão do
# usuário fica presa aqui e não vaza para as queries. Sem auto refresh: o
# servidor não pode renovar (e rotacionar) o refresh token que pertence ao app.
supabase_auth: Client = create_client(
    url, key, options=ClientOptions(auto_refresh_token=False, persist_session=False)
)
