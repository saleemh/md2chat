# API Documentation

This is a sample documentation file for testing the RAG system.

## Authentication

To authenticate with the API, you need to provide an API key in the header:

```bash
curl -H "Authorization: Bearer your-api-key" https://api.example.com/users
```

### API Key Requirements

- API keys must be at least 32 characters long
- Keys are case-sensitive
- Keys expire after 90 days

## User Management

### Creating Users

To create a new user, send a POST request to `/users` endpoint:

```json
{
  "name": "John Doe",
  "email": "john@example.com",
  "role": "user"
}
```

The response will include the user ID and creation timestamp.

### User Roles

The system supports three types of user roles:

- **Admin**: Full system access
- **User**: Standard user privileges  
- **Guest**: Read-only access

#### Admin Permissions

Admins can:
- Create and delete users
- Modify system settings
- Access audit logs
- Generate reports

## Rate Limiting

API endpoints are rate-limited to prevent abuse:

| Endpoint | Rate Limit |
|----------|------------|
| /users   | 100/hour   |
| /auth    | 10/minute  |
| /data    | 1000/hour  |

When rate limits are exceeded, the API returns a 429 status code.

## Error Handling

The API uses standard HTTP status codes:

- 200: Success
- 400: Bad Request
- 401: Unauthorized
- 403: Forbidden
- 404: Not Found
- 429: Too Many Requests
- 500: Internal Server Error

## Webhooks

You can configure webhooks to receive notifications about events:

1. Create a webhook endpoint on your server
2. Register the endpoint URL in your dashboard
3. Select which events to receive
4. Verify webhook signatures for security