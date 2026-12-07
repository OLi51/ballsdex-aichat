"""Stand-in for Ballsdex's settings singleton, with the fields the package reads."""


class _Settings:
    bot_name = "TestDex"
    collectible_name = "melody"
    plural_collectible_name = "melodies"
    about_description = ""
    currency_enabled = False
    currency_name = "coin"
    currency_plural = "coins"


settings = _Settings()
