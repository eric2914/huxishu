"""
1. 连接层：封装 Neo4j Driver 连接池与 session 管理。
"""

from __future__ import annotations

from typing import Any

from neo4j import GraphDatabase

from huxishu_app.config import DEFAULT_NEO4J_CONFIG, Neo4jConfig


class Neo4jClient:
    """轻量级 Neo4j 查询客户端，支持上下文管理。"""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
        config: Neo4jConfig = DEFAULT_NEO4J_CONFIG,
    ) -> None:
        self.uri = uri or config.uri
        self.user = user or config.user
        self.password = password if password is not None else config.password
        self.database = database or config.database
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "Neo4jClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self._driver.session(database=self.database) as session:
            result = session.run(cypher, parameters=params or {})
            return [record.data() for record in result]