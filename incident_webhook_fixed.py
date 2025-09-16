from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional
import json
import asyncio
import time
import uuid
from datetime import datetime
import os
from dotenv import load_dotenv
import openai

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set in .env")

# Set OpenAI API key
openai.api_key = OPENAI_API_KEY

# Initialize FastAPI app
app = FastAPI(
    title="Incident Response Webhook API",
    description="API for incident analysis and response automation",
    version="1.0.0"   
)

# --- Request/Response Models ---
class IncidentRequest(BaseModel):
    incident_description: str = Field(..., description="Description of the incident")
    severity_hint: Optional[str] = Field(None, description="Optional severity hint (low/medium/high/critical)")
    additional_context: Optional[Dict[str, Any]] = Field(None, description="Additional context or metadata")
    callback_url: Optional[str] = Field(None, description="URL to send results to (for async processing)")
    request_id: Optional[str] = Field(None, description="Custom request ID for tracking")

class IncidentResponse(BaseModel):
    request_id: str
    status: str  # "completed", "processing", "error"
    severity: Optional[str] = None
    summary: Optional[str] = None
    remediation: Optional[List[str]] = None
    confidence: Optional[str] = None
    ticket_created: Optional[Dict[str, Any]] = None
    handoff_required: Optional[bool] = None
    processing_time_seconds: Optional[float] = None
    timestamp: str
    error_message: Optional[str] = None

class QuickAnalysisRequest(BaseModel):
    incident_description: str = Field(..., description="Description of the incident")

class QuickAnalysisResponse(BaseModel):
    severity: str
    confidence: str
    immediate_actions: List[str]
    requires_detailed_analysis: bool

# --- Simulated ticket creation function ---
async def create_ticket(title: str, severity: str, summary: str) -> Dict[str, Any]:
    """Simulate ticket creation."""
    await asyncio.sleep(0.1)  # Simulate API call
    ts = int(time.time()) % 100000
    return {
        "id": f"TKT-{ts}",
        "title": title,
        "severity": severity,
        "summary": summary,
        "url": f"https://tickets.example.com/{ts}",
        "created_at": datetime.utcnow().isoformat()
    }

# --- OpenAI-based Analysis Functions ---
async def analyze_incident_with_openai(incident_description: str, additional_context: Optional[Dict] = None) -> Dict[str, Any]:
    """Analyze incident using OpenAI API."""
    
    # Prepare the prompt
    context_str = ""
    if additional_context:
        context_str = f"\nAdditional Context: {json.dumps(additional_context)}"
    
    prompt = f"""
You are an incident response expert. Analyze the following incident and provide a JSON response with this exact structure:

{{
  "severity": "<low|medium|high|critical>",
  "summary": "<brief incident summary>",
  "remediation": ["step1", "step2", "step3"],
  "confidence": "<high|medium|low>"
}}

Incident Description: {incident_description}{context_str}

Guidelines:
- severity: low (minor issues), medium (moderate impact), high (significant impact), critical (severe outage)
- summary: 1-2 sentence summary of the incident
- remediation: 3-7 specific actionable steps to resolve the incident
- confidence: how confident you are in this assessment

Return ONLY the JSON object, no other text.
"""

    try:
        response = await openai.ChatCompletion.acreate(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert incident response analyst. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.3
        )
        
        content = response.choices[0].message.content.strip()
        
        # Parse the JSON response
        try:
            result = json.loads(content)
            return result
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            return {
                "severity": "medium",
                "summary": "Unable to parse analysis result",
                "remediation": ["Contact system administrator", "Check system logs", "Monitor system status"],
                "confidence": "low"
            }
            
    except Exception as e:
        # Fallback analysis
        return {
            "severity": "medium", 
            "summary": f"Analysis failed: {str(e)}",
            "remediation": ["Manual investigation required", "Check system status", "Contact support team"],
            "confidence": "low"
        }

async def quick_triage_with_openai(incident_description: str) -> Dict[str, Any]:
    """Quick triage using OpenAI API."""
    
    prompt = f"""
Perform quick triage of this incident. Respond with JSON in this exact format:

{{
  "severity": "<low|medium|high|critical>",
  "confidence": "<high|medium|low>",
  "immediate_actions": ["action1", "action2", "action3"],
  "requires_detailed_analysis": <true|false>
}}

Incident: {incident_description}

Focus on immediate assessment and first response actions. Return ONLY JSON.
"""

    try:
        response = await openai.ChatCompletion.acreate(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a quick incident triage specialist. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
            temperature=0.2
        )
        
        content = response.choices[0].message.content.strip()
        result = json.loads(content)
        return result
        
    except Exception as e:
        # Fallback response
        return {
            "severity": "medium",
            "confidence": "low", 
            "immediate_actions": ["Investigate the issue", "Check system logs", "Monitor status"],
            "requires_detailed_analysis": True
        }

# --- Processing Functions ---
class IncidentProcessor:
    def __init__(self):
        pass
    
    async def process_incident(self, request: IncidentRequest) -> IncidentResponse:
        """Process full incident analysis."""
        start_time = time.time()
        request_id = request.request_id or str(uuid.uuid4())
        
        try:
            # Analyze with OpenAI
            analysis = await analyze_incident_with_openai(
                request.incident_description, 
                request.additional_context
            )
            
            # Create ticket if severity is high or critical
            ticket_info = None
            if analysis.get("severity") in ["high", "critical"]:
                ticket_info = await create_ticket(
                    title=f"Incident: {analysis.get('summary', 'Unknown')[:50]}",
                    severity=analysis.get("severity"),
                    summary=analysis.get("summary", "No summary available")
                )
            
            processing_time = time.time() - start_time
            
            return IncidentResponse(
                request_id=request_id,
                status="completed",
                severity=analysis.get("severity"),
                summary=analysis.get("summary"),
                remediation=analysis.get("remediation", []),
                confidence=analysis.get("confidence"),
                ticket_created=ticket_info,
                handoff_required=analysis.get("severity") == "critical",
                processing_time_seconds=round(processing_time, 2),
                timestamp=datetime.utcnow().isoformat()
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            return IncidentResponse(
                request_id=request_id,
                status="error",
                processing_time_seconds=round(processing_time, 2),
                timestamp=datetime.utcnow().isoformat(),
                error_message=str(e)
            )
    
    async def quick_analysis(self, request: QuickAnalysisRequest) -> QuickAnalysisResponse:
        """Perform quick incident triage."""
        try:
            analysis = await quick_triage_with_openai(request.incident_description)
            
            return QuickAnalysisResponse(
                severity=analysis.get("severity"),
                confidence=analysis.get("confidence"),
                immediate_actions=analysis.get("immediate_actions", []),
                requires_detailed_analysis=analysis.get("requires_detailed_analysis", True)
            )
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

# Initialize processor
processor = IncidentProcessor()

# --- API Endpoints ---

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "Incident Response Webhook API",
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/analyze", response_model=IncidentResponse)
async def analyze_incident(request: IncidentRequest):
    """
    Full incident analysis endpoint.
    
    Use this for comprehensive incident analysis including:
    - Severity assessment
    - Detailed remediation steps
    - Automatic ticket creation for high/critical incidents
    - Handoff requirements
    """
    return await processor.process_incident(request)

@app.post("/quick-triage", response_model=QuickAnalysisResponse)
async def quick_triage(request: QuickAnalysisRequest):
    """
    Quick incident triage endpoint.
    
    Use this for immediate assessment and first response:
    - Fast severity assessment
    - Immediate actions to take
    - Whether detailed analysis is needed
    """
    return await processor.quick_analysis(request)

@app.post("/webhook/incident")
async def incident_webhook(request: IncidentRequest, background_tasks: BackgroundTasks):
    """
    Webhook endpoint for external systems (n8n, Zapier, etc.).
    
    Accepts incident data and returns immediate response.
    For async processing, provide a callback_url.
    """
    if request.callback_url:
        # Process in background and send result to callback URL
        background_tasks.add_task(process_and_callback, request)
        return {
            "message": "Incident received and processing started",
            "request_id": request.request_id or str(uuid.uuid4()),
            "status": "processing",
            "callback_url": request.callback_url
        }
    else:
        # Process synchronously
        return await processor.process_incident(request)

async def process_and_callback(request: IncidentRequest):
    """Background task to process incident and send result to callback URL."""
    import httpx
    
    result = await processor.process_incident(request)
    
    if request.callback_url:
        try:
            async with httpx.AsyncClient() as client:
                await client.post(request.callback_url, json=result.dict())
        except Exception as e:
            print(f"Failed to send callback: {e}")

# --- n8n Specific Endpoints ---

@app.post("/n8n/simple")
async def n8n_simple_endpoint(request: Request):
    """
    Ultra-simple endpoint for n8n workflows.
    
    Send just the incident description as plain text in the request body.
    Perfect for simple n8n HTTP Request nodes.
    """
    try:
        # Read the raw body as bytes and decode to string
        body_bytes = await request.body()
        incident_description = body_bytes.decode('utf-8').strip()
        
        if not incident_description:
            return {
                "success": False,
                "error": "No incident description provided"
            }
        
        # Create incident request
        incident_request = IncidentRequest(
            incident_description=incident_description,
            request_id=str(uuid.uuid4())
        )
        
        result = await processor.process_incident(incident_request)
        
        # Return simplified format for n8n
        return {
            "success": result.status == "completed",
            "severity": result.severity,
            "summary": result.summary,
            "actions": result.remediation,
            "ticket_id": result.ticket_created.get("id") if result.ticket_created else None,
            "critical_handoff": result.handoff_required,
            "processing_time": result.processing_time_seconds
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

@app.post("/n8n/flexible")
async def n8n_flexible_endpoint(request: Request):
    """
    Flexible endpoint that handles both JSON and plain text from n8n.
    
    Accepts:
    1. Plain text body: "incident description here"
    2. JSON body: {"text": "incident description", "message": "...", etc.}
    """
    try:
        # Get content type
        content_type = request.headers.get("content-type", "").lower()
        
        # Read raw body
        body_bytes = await request.body()
        
        if not body_bytes:
            return {"success": False, "error": "Empty request body"}
        
        incident_description = ""
        
        if "application/json" in content_type:
            # Handle JSON body
            try:
                body_str = body_bytes.decode('utf-8')
                json_body = json.loads(body_str)
                
                # Try different possible field names
                incident_description = (
                    json_body.get('text') or 
                    json_body.get('message') or 
                    json_body.get('incident_description') or
                    json_body.get('description') or
                    str(json_body)  # fallback to string representation
                )
            except json.JSONDecodeError:
                return {"success": False, "error": "Invalid JSON format"}
        else:
            # Handle plain text body
            incident_description = body_bytes.decode('utf-8').strip()
        
        if not incident_description:
            return {"success": False, "error": "No incident description found"}
        
        # Process the incident
        incident_request = IncidentRequest(
            incident_description=incident_description,
            request_id=str(uuid.uuid4())
        )
        
        result = await processor.process_incident(incident_request)
        
        # Return simplified format
        return {
            "success": result.status == "completed",
            "severity": result.severity,
            "summary": result.summary,
            "actions": result.remediation,
            "ticket_id": result.ticket_created.get("id") if result.ticket_created else None,
            "critical_handoff": result.handoff_required,
            "processing_time": result.processing_time_seconds
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

@app.post("/n8n/incident")
async def n8n_incident_endpoint(
    incident_description: str,
    severity_hint: Optional[str] = None,
    additional_info: Optional[str] = None
):
    """
    Simplified endpoint optimized for n8n workflows.
    
    Parameters can be passed as form data or JSON.
    Only incident_description is required.
    Returns simplified response format.
    """
    additional_context = {}
    if additional_info:
        additional_context["additional_info"] = additional_info
    
    request = IncidentRequest(
        incident_description=incident_description,
        severity_hint=severity_hint,
        additional_context=additional_context if additional_context else None
    )
    
    result = await processor.process_incident(request)
    
    # Return simplified format for n8n
    return {
        "success": result.status == "completed",
        "severity": result.severity,
        "summary": result.summary,
        "actions": result.remediation,
        "ticket_id": result.ticket_created.get("id") if result.ticket_created else None,
        "critical_handoff": result.handoff_required,
        "processing_time": result.processing_time_seconds,
        "raw_response": result.dict()
    }

# --- Example Endpoints for Testing ---

@app.get("/examples")
async def get_examples():
    """Get example requests for testing."""
    return {
        "full_analysis_example": {
            "incident_description": "Payment gateway returning 502 errors across multiple hosts",
            "severity_hint": "high",
            "additional_context": {
                "error_rate": "12%",
                "affected_users": 500,
                "start_time": "02:14 UTC"
            },
            "request_id": "incident-001"
        },
        "quick_triage_example": {
            "incident_description": "Database connection timeouts in production"
        },
        "webhook_example": {
            "incident_description": "API gateway health check failures",
            "callback_url": "https://your-n8n-webhook.com/callback"
        },
        "n8n_simple_example": {
            "method": "POST",
            "url": "/n8n/simple",
            "body": "Payment gateway returning 502 errors affecting users",
            "content_type": "text/plain"
        },
        "n8n_json_example": {
            "method": "POST", 
            "url": "/n8n/incident",
            "body": {
                "incident_description": "Database connection timeouts"
            }
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("🚨 Starting Incident Response Webhook API...")
    print("📡 Available endpoints:")
    print("  POST /analyze - Full incident analysis")
    print("  POST /quick-triage - Quick assessment")
    print("  POST /webhook/incident - General webhook")
    print("  POST /n8n/incident - n8n optimized endpoint")
    print("  POST /n8n/simple - Ultra-simple n8n endpoint (plain text)")
    print("  POST /n8n/flexible - Flexible n8n endpoint (JSON/text)")
    print("  GET /examples - Example requests")
    print("  GET / - Health check")
    print("\n🔗 API Documentation: http://localhost:8000/docs")
    print("📋 Simple n8n Guide: See SIMPLE_N8N_GUIDE.md")
    
    uvicorn.run("incident_webhook_fixed:app", host="0.0.0.0", port=8000, reload=False)