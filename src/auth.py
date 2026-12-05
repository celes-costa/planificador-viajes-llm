"""Acceso restringido a la demo pública con un usuario y una contraseña únicos.

Las credenciales se leen de los secretos de Streamlit Cloud (APP_USER y APP_PASSWORD) y nunca están en el
repositorio. Si no se definen (ejecución local), la aplicación no pide acceso.
"""
from __future__ import annotations

import hmac


def access_required(user: str | None, password: str | None) -> bool:
    return bool(user) and bool(password)


def check_credentials(user_in: str, password_in: str, user: str, password: str) -> bool:
    """Compara en tiempo constante para no dar pistas por el tiempo de respuesta."""
    ok_user = hmac.compare_digest((user_in or "").strip().encode("utf-8"), user.encode("utf-8"))
    ok_pass = hmac.compare_digest((password_in or "").encode("utf-8"), password.encode("utf-8"))
    return ok_user and ok_pass
