import os

SECRET_KEY = "tests"
INSTALLED_APPS = ["bd_models", "aichat"]
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": os.environ["AICHAT_TEST_DB"]}}
USE_TZ = True
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
