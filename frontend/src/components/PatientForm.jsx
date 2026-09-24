import React, { useState } from 'react'
import axios from 'axios'
import { AlertTriangle, Info, CheckCircle, Activity, Printer, Mic, Camera } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import Chatbot from './Chatbot'

export default function PatientForm() {
  const [formData, setFormData] = useState({
    age: 50, bp: 80, sg: 1.020, al: 0, su: 0, rbc: 'normal', pc: 'normal',
    pcc: 'notpresent', ba: 'notpresent', bgr: 120, bu: 40, sc: 1.2,
    sod: 135, pot: 4.5, hemo: 15, pcv: 44, wbcc: 8000, rbcc: 5.2,
    htn: 'no', dm: 'no', cad: 'no', appet: 'good', pe: 'no', ane: 'no'
  })

  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [isListening, setIsListening] = useState(false)

  const startVoiceInput = () => {
    if (!('webkitSpeechRecognition' in window)) {
      alert("Your browser does not support Voice Input. Try Chrome.")
      return
    }
    
    const recognition = new window.webkitSpeechRecognition()
    recognition.continuous = false
    recognition.interimResults = false
    recognition.lang = 'en-US'
    
    recognition.onstart = () => setIsListening(true)
    recognition.onend = () => setIsListening(false)
    recognition.onerror = () => setIsListening(false)
    
    recognition.onresult = (event) => {
      const text = event.results[0][0].transcript.toLowerCase()
      console.log("Heard:", text)
      
      const newFormData = { ...formData }
      
      // Simple Regex parsing for clinical parameters
      const ageMatch = text.match(/age (?:is )?(\d+)/)
      if (ageMatch) newFormData.age = parseFloat(ageMatch[1])
        
      const bpMatch = text.match(/blood pressure (?:is )?(\d+)/)
      if (bpMatch) newFormData.bp = parseFloat(bpMatch[1])
        
      const hemoMatch = text.match(/hemoglobin (?:is )?([\d.]+)/)
      if (hemoMatch) newFormData.hemo = parseFloat(hemoMatch[1])
        
      const scMatch = text.match(/creatinine (?:is )?([\d.]+)/)
      if (scMatch) newFormData.sc = parseFloat(scMatch[1])
        
      if (text.includes("hypertension") && text.includes("yes")) newFormData.htn = 'yes'
      if (text.includes("hypertension") && text.includes("no")) newFormData.htn = 'no'
      
      setFormData(newFormData)
      alert("Voice parsed successfully! Check the updated fields.")
    }
    
    recognition.start()
  }

  const handlePrint = () => {
    const element = document.getElementById('pdf-content')
    const opt = {
      margin: 0.5,
      filename: `CKD_AI_Report_${new Date().getTime()}.pdf`,
      image: { type: 'jpeg', quality: 0.98 },
      html2canvas: { scale: 2, useCORS: true },
      jsPDF: { unit: 'in', format: 'letter', orientation: 'portrait' }
    }
    
    import('html2pdf.js').then(html2pdf => {
      html2pdf.default().set(opt).from(element).save()
    })
  }

  const handleScanReport = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    
    setLoading(true)
    const formDataPayload = new FormData()
    formDataPayload.append('file', file)
    
    try {
      const res = await axios.post('http://localhost:8000/api/scan-report', formDataPayload)
      if (res.data.success) {
        setFormData(prev => ({
          ...prev,
          ...res.data.extracted_data
        }))
        alert("Report scanned successfully! Form has been auto-filled.")
      }
    } catch (err) {
      alert("Failed to scan lab report.")
    } finally {
      setLoading(false)
      e.target.value = null // reset input
    }
  }

  const handleChange = (e) => {
    const { name, value, type } = e.target
    setFormData(prev => ({
      ...prev,
      [name]: type === 'number' ? parseFloat(value) : value
    }))
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setResult(null)
    
    try {
      const res = await axios.post('http://localhost:8000/api/predict', formData)
      setResult(res.data)
    } catch (err) {
      alert("Error connecting to backend API. Please make sure the FastAPI server is running.")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-8 print:block print:max-w-full relative">
      <div className="bg-white p-6 rounded-lg shadow-md border border-slate-200 print:hidden">
        <div className="flex justify-between items-center mb-4 border-b pb-2">
          <h2 className="text-2xl font-bold text-blue-900">Clinical Risk Assessment Input</h2>
          <div className="flex gap-2">
            <label className="flex items-center gap-2 bg-emerald-100 text-emerald-700 hover:bg-emerald-200 px-3 py-1.5 rounded-full text-sm font-semibold transition cursor-pointer">
              <Camera size={16} />
              Scan Report
              <input type="file" accept="image/*" onChange={handleScanReport} className="hidden" />
            </label>
            <button 
              type="button" 
              onClick={startVoiceInput}
              className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-sm font-semibold transition ${isListening ? 'bg-red-500 text-white animate-pulse' : 'bg-blue-100 text-blue-700 hover:bg-blue-200'}`}
            >
              <Mic size={16} />
              {isListening ? "Listening..." : "Voice Auto-Fill"}
            </button>
          </div>
        </div>
        <form onSubmit={handleSubmit} className="space-y-4">
          
          <div className="grid grid-cols-2 gap-4">
            <div><label className="block text-sm font-medium">Age</label><input type="number" name="age" value={formData.age} onChange={handleChange} className="w-full border p-2 rounded" /></div>
            <div><label className="block text-sm font-medium">Blood Pressure (bp)</label><input type="number" name="bp" value={formData.bp} onChange={handleChange} className="w-full border p-2 rounded" /></div>
            <div><label className="block text-sm font-medium">Specific Gravity (sg)</label><input type="number" step="0.005" name="sg" value={formData.sg} onChange={handleChange} className="w-full border p-2 rounded" /></div>
            <div><label className="block text-sm font-medium">Albumin (al)</label><input type="number" name="al" value={formData.al} onChange={handleChange} className="w-full border p-2 rounded" /></div>
            <div><label className="block text-sm font-medium">Serum Creatinine (sc)</label><input type="number" step="0.1" name="sc" value={formData.sc} onChange={handleChange} className="w-full border p-2 rounded" /></div>
            <div><label className="block text-sm font-medium">Hemoglobin (hemo)</label><input type="number" step="0.1" name="hemo" value={formData.hemo} onChange={handleChange} className="w-full border p-2 rounded" /></div>
          </div>

          <h3 className="font-semibold text-slate-700 pt-2 border-t">Categorical Indicators</h3>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium">Hypertension (htn)</label>
              <select name="htn" value={formData.htn} onChange={handleChange} className="w-full border p-2 rounded">
                <option value="no">No</option><option value="yes">Yes</option>
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium">Diabetes (dm)</label>
              <select name="dm" value={formData.dm} onChange={handleChange} className="w-full border p-2 rounded">
                <option value="no">No</option><option value="yes">Yes</option>
              </select>
            </div>
          </div>

          <button type="submit" disabled={loading} className="w-full bg-blue-600 text-white p-3 rounded-lg font-bold hover:bg-blue-700 transition mt-4">
            {loading ? "Analyzing Clinical Data..." : "Predict Health Risk"}
          </button>
        </form>
      </div>

      <div>
        {result ? (
          <div id="pdf-content" className="bg-white p-6 rounded-lg shadow-md border border-slate-200 sticky top-4 print:shadow-none print:border-none print:p-0">
            <div className="flex justify-between items-start mb-6 border-b pb-2">
              <h2 className="text-2xl font-bold text-slate-800">Unified Risk Assessment</h2>
              <button 
                onClick={handlePrint}
                className="print:hidden flex items-center gap-2 bg-slate-100 hover:bg-slate-200 text-slate-700 px-3 py-1.5 rounded-md text-sm font-semibold transition"
              >
                <Printer size={16} /> Save PDF Report
              </button>
            </div>
            
            <div className={`p-4 rounded-lg mb-4 flex items-center gap-4 ${result.prediction === 'CKD' ? 'bg-red-50 text-red-900 border-red-200 border' : 'bg-green-50 text-green-900 border-green-200 border'}`}>
              {result.prediction === 'CKD' ? <AlertTriangle size={32} className="text-red-600"/> : <CheckCircle size={32} className="text-green-600"/>}
              <div>
                <p className="text-sm font-semibold uppercase opacity-80">Clinical CKD Prediction</p>
                <p className="text-3xl font-black">{result.prediction}</p>
                <p className="text-sm mt-1">Probability: {(result.probability * 100).toFixed(1)}% | Risk Level: {result.risk_level}</p>
              </div>
            </div>

            {result.recommendations && result.recommendations.length > 0 && (
              <div className="mb-6 bg-blue-50 border border-blue-200 p-4 rounded-lg">
                <h3 className="font-bold text-blue-900 mb-2 flex items-center gap-2"><Info size={18}/> AI Dietary & Lifestyle Recommendations</h3>
                <ul className="list-disc pl-5 text-sm text-blue-800 space-y-1">
                  {result.recommendations.map((rec, idx) => (
                    <li key={idx}>{rec}</li>
                  ))}
                </ul>
              </div>
            )}

            <h3 className="font-bold text-slate-700 mb-2 flex items-center gap-2"><Info size={18}/> Explainable AI (SHAP)</h3>
            <p className="text-sm text-slate-600 mb-4">Top clinical factors contributing to this prediction:</p>
            
            {result.important_features && result.important_features.length > 0 ? (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={result.important_features} layout="vertical" margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                    <XAxis type="number" />
                    <YAxis dataKey="feature" type="category" width={80} />
                    <Tooltip />
                    <Bar dataKey="impact" fill="#3b82f6" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="bg-slate-50 p-4 rounded text-center text-slate-500 text-sm border">
                Explainability (SHAP) values are not currently available for this prediction.
              </div>
            )}
            
          </div>
        ) : (
          <div className="bg-slate-100 p-8 rounded-lg border border-slate-200 border-dashed flex flex-col items-center justify-center text-slate-500 h-full min-h-[400px]">
            <Activity size={48} className="mb-4 opacity-50" />
            <p className="text-center">Enter patient parameters, optionally upload a scan, and click Predict to run the unified Multimodal AI analysis.</p>
          </div>
        )}
      </div>

      {result && <Chatbot resultData={result} patientData={formData} />}
    </div>
  )
}
