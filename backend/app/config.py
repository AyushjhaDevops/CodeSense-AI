from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CodeSense AI"
    app_version: str = "0.1.0"
    app_description: str = (
        "An intelligent semantic code search engine "
        "powered by custom neural embeddings."
    )
    debug: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
