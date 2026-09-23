import React, { useState } from 'react'
import axios from 'axios'
import { UploadCloud, Image as ImageIcon, CheckCircle, AlertTriangle, Printer } from 'lucide-react'

export default function ImageUpload() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)

  const handlePrint = () => {
    window.print()
  }

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0]
      setFile(selectedFile)
      
      const fileReader = new FileReader()
      fileReader.onload = (e) => setPreviewUrl(e.target.result)
      fileReader.readAsDataURL(selectedFile)
      setResult(null)
    }
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!file) return

    setLoading(true)
    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await axios.post('http://localhost:8000/api/predict-image', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      setResult(res.data)
    } catch (err) {
      alert("Error analyzing image. Ensure backend has PyTorch configured.")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-4xl mx-auto grid grid-cols-1 md:grid-cols-2 gap-8 print:block print:max-w-full">
      
      <div className="bg-white p-6 rounded-lg shadow-md border border-slate-200 h-full flex flex-col print:hidden">
        <h2 className="text-2xl font-bold mb-4 text-blue-900 border-b pb-2">Kidney CT Scan</h2>
        
        <form onSubmit={handleSubmit} className="flex-grow flex flex-col justify-center">
          <div className="mb-6 flex flex-col items-center justify-center border-2 border-dashed border-slate-300 rounded-lg p-6 bg-slate-50 hover:bg-slate-100 transition cursor-pointer relative overflow-hidden h-64">
            <input 
              type="file" 
              accept="image/*" 
              onChange={handleFileChange} 
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
            />
            
            {previewUrl ? (
              <img src={previewUrl} alt="CT Scan preview" className="h-full object-contain" />
            ) : (
              <div className="text-center text-slate-500">
                <UploadCloud size={48} className="mx-auto mb-2 opacity-60" />
                <p className="font-semibold">Click or drag image to upload</p>
                <p className="text-sm mt-1">Supports JPG, PNG</p>
              </div>
            )}
          </div>
          
          <button 
            type="submit" 
            disabled={loading || !file} 
            className="w-full bg-blue-600 text-white p-3 rounded-lg font-bold hover:bg-blue-700 transition disabled:opacity-50"
          >
            {loading ? "Analyzing Image..." : "Run AI Diagnostics"}
          </button>
        </form>
      </div>

      <div className="h-full">
        {result ? (
          <div className="bg-white p-6 rounded-lg shadow-md border border-slate-200 h-full print:shadow-none print:border-none print:p-0">
            <div className="flex justify-between items-start mb-6 border-b pb-2">
              <h2 className="text-2xl font-bold text-slate-800">AI Analysis Report</h2>
              <button 
                onClick={handlePrint}
                className="print:hidden flex items-center gap-2 bg-slate-100 hover:bg-slate-200 text-slate-700 px-3 py-1.5 rounded-md text-sm font-semibold transition"
              >
                <Printer size={16} /> Save PDF Report
              </button>
            </div>
            
            <div className={`p-4 rounded-lg mb-6 flex items-center gap-4 ${result.prediction !== 'Normal' ? 'bg-amber-50 text-amber-900 border-amber-200 border' : 'bg-green-50 text-green-900 border-green-200 border'}`}>
              {result.prediction !== 'Normal' ? <AlertTriangle size={32} className="text-amber-600"/> : <CheckCircle size={32} className="text-green-600"/>}
              <div>
                <p className="text-sm font-semibold uppercase opacity-80">Detected Condition</p>
                <p className="text-3xl font-black">{result.prediction}</p>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 mb-6">
              <div className="bg-slate-50 p-4 rounded border text-center">
                <p className="text-sm text-slate-500 font-semibold">AI Confidence</p>
                <p className="text-2xl font-bold text-slate-800">{(result.confidence * 100).toFixed(1)}%</p>
              </div>
              <div className="bg-slate-50 p-4 rounded border text-center">
                <p className="text-sm text-slate-500 font-semibold">AI Model</p>
                <p className="text-lg font-bold text-slate-800 mt-2">{result.model_used}</p>
              </div>
            </div>

            {result.heatmap_base64 && (
              <div className="mb-6 border border-slate-200 rounded-lg overflow-hidden shadow-sm">
                <div className="bg-slate-50 p-2 border-b text-center font-bold text-slate-700 text-sm">
                  Grad-CAM Heatmap (Anomaly Localization)
                </div>
                <img 
                  src={`data:image/jpeg;base64,${result.heatmap_base64}`} 
                  alt="Grad-CAM Heatmap" 
                  className="w-full object-cover"
                />
              </div>
            )}

            <div className="text-sm text-slate-500 bg-slate-50 p-4 rounded border">
              <p className="font-semibold text-slate-700 mb-1 flex items-center gap-1"><ImageIcon size={16}/> Disclaimer</p>
              This is a demonstration of CT scan image classification. The current model is a highly tuned MobileNetV2 architecture trained on a dataset of over 12,000 images.
            </div>
            
          </div>
        ) : (
          <div className="bg-slate-100 p-8 rounded-lg border border-slate-200 border-dashed flex flex-col items-center justify-center text-slate-500 h-full min-h-[400px]">
            <ImageIcon size={48} className="mb-4 opacity-50" />
            <p className="text-center">Upload a CT scan image and click <br/>"Run AI Diagnostics" to see results.</p>
          </div>
        )}
      </div>
    </div>
  )
}
