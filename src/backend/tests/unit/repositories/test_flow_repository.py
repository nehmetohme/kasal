"""
Unit tests for FlowRepository.

Tests the functionality of flow repository including
CRUD operations, UUID handling, cascading deletes, and error handling.
"""

import uuid
from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.flow import Flow
from src.repositories.flow_repository import FlowRepository


# Mock flow model
class MockFlow:
    def __init__(
        self,
        id=None,
        name="Test Flow",
        crew_id=None,
        description="Test Description",
        created_at=None,
        updated_at=None,
    ):
        self.id = id or uuid.uuid4()
        self.name = name
        self.crew_id = crew_id or uuid.uuid4()
        self.description = description
        self.created_at = created_at or datetime.utcnow()
        self.updated_at = updated_at or datetime.utcnow()


# Mock SQLAlchemy result objects
class MockScalars:
    def __init__(self, results):
        self.results = results

    def first(self):
        return self.results[0] if self.results else None

    def all(self):
        return self.results


class MockResult:
    def __init__(self, results, rowcount=0):
        self._scalars = MockScalars(results)
        self._rows = results if results and isinstance(results[0], tuple) else []
        self.rowcount = rowcount

    def scalars(self):
        return self._scalars

    def fetchall(self):
        return self._rows


@pytest.fixture
def mock_async_session():
    """Create a mock async database session."""
    session = AsyncMock(spec=AsyncSession)
    session.execute = AsyncMock()
    session.add = AsyncMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    return session


@pytest.fixture
def flow_repository(mock_async_session):
    """Create a flow repository with async session."""
    return FlowRepository(session=mock_async_session)


@pytest.fixture
def sample_flows():
    """Create sample flows for testing."""
    crew_id_1 = uuid.uuid4()
    crew_id_2 = uuid.uuid4()
    return [
        MockFlow(id=uuid.uuid4(), name="Flow 1", crew_id=crew_id_1),
        MockFlow(id=uuid.uuid4(), name="Flow 2", crew_id=crew_id_1),
        MockFlow(id=uuid.uuid4(), name="Flow 3", crew_id=crew_id_2),
    ]


@pytest.fixture
def sample_flow_data():
    """Create sample flow data for creation."""
    return {
        "name": "new_flow",
        "description": "A new test flow",
        "crew_id": uuid.uuid4(),
    }


class TestFlowRepositoryInit:
    """Test cases for FlowRepository initialization."""

    def test_init_success(self, mock_async_session):
        """Test successful initialization."""
        repository = FlowRepository(session=mock_async_session)

        assert repository.model == Flow
        assert repository.session == mock_async_session


class TestFlowRepositoryFindByName:
    """Test cases for find_by_name method."""

    @pytest.mark.asyncio
    async def test_find_by_name_success(self, flow_repository, mock_async_session):
        """Test successful flow search by name."""
        flow = MockFlow(name="test_flow")
        mock_result = MockResult([flow])
        mock_async_session.execute.return_value = mock_result

        result = await flow_repository.find_by_name("test_flow")

        assert result == flow
        mock_async_session.execute.assert_called_once()
        # Verify the query was constructed correctly
        call_args = mock_async_session.execute.call_args[0][0]
        assert isinstance(call_args, type(select(Flow)))

    @pytest.mark.asyncio
    async def test_find_by_name_not_found(self, flow_repository, mock_async_session):
        """Test find by name when flow not found."""
        mock_result = MockResult([])
        mock_async_session.execute.return_value = mock_result

        result = await flow_repository.find_by_name("nonexistent")

        assert result is None
        mock_async_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_find_by_name_exception_handling(
        self, flow_repository, mock_async_session
    ):
        """Test find by name with database exception."""
        mock_async_session.execute.side_effect = Exception("Database error")

        with pytest.raises(Exception, match="Database error"):
            await flow_repository.find_by_name("test_flow")


class TestFlowRepositoryFindAll:
    """Test cases for find_all method."""

    @pytest.mark.asyncio
    async def test_find_all_success(
        self, flow_repository, mock_async_session, sample_flows
    ):
        """Test successful retrieval of all flows."""
        mock_result = MockResult(sample_flows)
        mock_async_session.execute.return_value = mock_result

        result = await flow_repository.find_all()

        assert len(result) == len(sample_flows)
        assert result == sample_flows
        mock_async_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_find_all_empty_result(self, flow_repository, mock_async_session):
        """Test find all when no flows exist."""
        mock_result = MockResult([])
        mock_async_session.execute.return_value = mock_result

        result = await flow_repository.find_all()

        assert result == []
        mock_async_session.execute.assert_called_once()


class TestFlowRepositoryIntegration:
    """Integration test cases testing method interactions."""

    @pytest.mark.asyncio
    async def test_create_then_find_by_name_flow(
        self, flow_repository, mock_async_session
    ):
        """Test the flow from create to find by name."""
        flow_data = {"name": "integration_flow", "crew_id": uuid.uuid4()}

        with patch("src.repositories.flow_repository.Flow") as mock_flow_class:
            created_flow = MockFlow(name="integration_flow")
            mock_flow_class.return_value = created_flow

            # Mock find_by_name for retrieval
            mock_result = MockResult([created_flow])
            mock_async_session.execute.return_value = mock_result

            # Create flow using inherited create method
            with patch.object(
                flow_repository, "create", return_value=created_flow
            ) as mock_create:
                create_result = await flow_repository.create(flow_data)

                # Find flow by name
                find_result = await flow_repository.find_by_name("integration_flow")

                assert create_result == created_flow
                assert find_result == created_flow
                mock_create.assert_called_once_with(flow_data)
                mock_async_session.execute.assert_called_once()


class TestFlowRepositoryErrorHandling:
    """Test cases for error handling scenarios."""

    @pytest.mark.asyncio
    async def test_find_by_name_database_error(
        self, flow_repository, mock_async_session
    ):
        """Test find by name with database error."""
        mock_async_session.execute.side_effect = Exception("Connection lost")

        with pytest.raises(Exception, match="Connection lost"):
            await flow_repository.find_by_name("test_flow")

    @pytest.mark.asyncio
    async def test_find_all_database_error(self, flow_repository, mock_async_session):
        """Test find all with database error."""
        mock_async_session.execute.side_effect = Exception("Database offline")

        with pytest.raises(Exception, match="Database offline"):
            await flow_repository.find_all()
