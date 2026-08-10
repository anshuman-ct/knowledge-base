"use client";

import { useState, useEffect } from "react";
import { ChevronDown, FileText } from "lucide-react";
import Link from "next/link";

interface Module {
  name: string;
  start: number;
  end: number;
}

interface ChecklistAccordionProps {
  baseUrl: string;
  modules: Module[];
  items: string[];
  itemsWithContent?: number[];
}

export default function ChecklistAccordion({ baseUrl, modules, items, itemsWithContent = [] }: ChecklistAccordionProps) {
  const [openModules, setOpenModules] = useState<Record<number, boolean>>({ 0: true });
  const [checkedItems, setCheckedItems] = useState<Set<number>>(new Set());
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    const saved = localStorage.getItem(`checklist-progress-${baseUrl}`);
    if (saved) {
      setCheckedItems(new Set(JSON.parse(saved)));
    }
    setMounted(true);
  }, [baseUrl]);

  const toggleCheck = (globalIndex: number) => {
    setCheckedItems(prev => {
      const next = new Set(prev);
      if (next.has(globalIndex)) {
        next.delete(globalIndex);
      } else {
        next.add(globalIndex);
      }
      localStorage.setItem(`checklist-progress-${baseUrl}`, JSON.stringify(Array.from(next)));
      return next;
    });
  };

  const resetProgress = () => {
    if (window.confirm("Are you sure you want to reset all your progress in this checklist?")) {
      setCheckedItems(new Set());
      localStorage.removeItem(`checklist-progress-${baseUrl}`);
    }
  };

  const toggleModule = (index: number) => {
    setOpenModules(prev => ({
      ...prev,
      [index]: !prev[index]
    }));
  };

  if (!mounted) {
    return <div className="min-h-[400px] animate-pulse bg-muted/20 rounded-2xl"></div>;
  }

  const completedModulesCount = modules.filter(mod => {
    const moduleItems = items.slice(mod.start, mod.end);
    if (moduleItems.length === 0) return false;
    for (let i = mod.start; i < mod.end; i++) {
      if (!checkedItems.has(i)) return false;
    }
    return true;
  }).length;

  const totalModules = modules.length;
  const completedItemsCount = checkedItems.size;
  const totalItems = items.length;
  const overallProgress = totalItems === 0 ? 0 : (completedItemsCount / totalItems) * 100;
  
  const radius = 36;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (overallProgress / 100) * circumference;

  return (
    <div className="space-y-8">
      {/* Progress Section */}
      <div className="bg-card border border-border rounded-2xl p-6 shadow-sm flex flex-col sm:flex-row items-center gap-6">
        <div className="relative w-24 h-24 flex-shrink-0">
          <svg className="w-24 h-24 transform -rotate-90">
            <circle
              className="text-muted"
              strokeWidth="8"
              stroke="currentColor"
              fill="transparent"
              r="36"
              cx="48"
              cy="48"
            />
            <circle
              className="text-primary transition-all duration-1000 ease-in-out"
              strokeWidth="8"
              strokeDasharray={circumference}
              strokeDashoffset={strokeDashoffset}
              strokeLinecap="round"
              stroke="currentColor"
              fill="transparent"
              r="36"
              cx="48"
              cy="48"
            />
          </svg>
          <div className="absolute inset-0 flex items-center justify-center flex-col">
            <span className="text-xl font-bold text-primary">{Math.round(overallProgress)}%</span>
          </div>
        </div>

        <div className="flex-1 w-full space-y-4">
          <div className="flex justify-between items-start gap-4">
            <div>
              <h3 className="text-xl font-bold text-foreground mb-1">Curriculum Progress</h3>
              <p className="text-sm text-muted-foreground">Keep tracking your journey! Complete modules by checking off all topics inside.</p>
            </div>
            <button 
              onClick={resetProgress}
              className="text-xs font-semibold text-destructive/80 hover:text-destructive transition-colors px-3 py-1.5 rounded-full bg-destructive/10 hover:bg-destructive/20 flex-shrink-0"
            >
              Reset
            </button>
          </div>
          
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-muted/30 rounded-xl p-3 border border-border/50">
              <div className="text-sm text-muted-foreground mb-1">Modules</div>
              <div className="text-lg font-semibold text-foreground">{completedModulesCount} <span className="text-muted-foreground text-sm font-normal">/ {totalModules}</span></div>
            </div>
            <div className="bg-muted/30 rounded-xl p-3 border border-border/50">
              <div className="text-sm text-muted-foreground mb-1">Topics</div>
              <div className="text-lg font-semibold text-foreground">{completedItemsCount} <span className="text-muted-foreground text-sm font-normal">/ {totalItems}</span></div>
            </div>
          </div>
        </div>
      </div>

      {/* Accordion List */}
      <div className="space-y-6">
        {modules.map((mod, modIndex) => {
          const moduleItems = items.slice(mod.start, mod.end);
          if (moduleItems.length === 0) return null;
          
          const isOpen = openModules[modIndex];
          let modCompletedItems = 0;
          for (let i = mod.start; i < mod.end; i++) {
            if (checkedItems.has(i)) modCompletedItems++;
          }
          const isModCompleted = modCompletedItems === moduleItems.length;

          return (
            <div key={modIndex} className={`rounded-2xl border transition-colors duration-300 bg-card ${isOpen ? 'border-primary/50 shadow-md' : 'border-border shadow-sm'}`}>
              <button
                onClick={() => toggleModule(modIndex)}
                className="w-full flex items-center justify-between p-6 text-left hover:bg-muted/30 transition-colors rounded-2xl focus:outline-none"
              >
                <div className="flex-1 pr-4">
                  <h4 className={`text-xl font-bold transition-colors flex items-center gap-3 ${isOpen ? 'text-primary' : 'text-foreground'}`}>
                    {mod.name}
                    {isModCompleted && (
                      <span className="inline-flex items-center justify-center w-6 h-6 rounded-full bg-primary/20 text-primary text-xs">
                        ✓
                      </span>
                    )}
                  </h4>
                  <div className="flex items-center flex-wrap gap-4 mt-3">
                    <div className="flex items-center gap-3">
                      <p className="text-sm text-muted-foreground font-medium whitespace-nowrap">
                        {moduleItems.length} topics
                      </p>
                      <span className="text-muted-foreground/40 text-xs">•</span>
                      <p className="text-sm text-muted-foreground font-medium whitespace-nowrap">
                        {modCompletedItems} completed
                      </p>
                    </div>
                    
                    <div className="flex-1 min-w-[120px] max-w-[240px] flex items-center gap-3 hidden sm:flex">
                      <div className="h-1.5 flex-1 bg-muted rounded-full overflow-hidden">
                        <div 
                          className="h-full bg-primary rounded-full transition-all duration-500" 
                          style={{ width: `${(modCompletedItems / moduleItems.length) * 100}%` }} 
                        />
                      </div>
                      <span className="text-xs text-muted-foreground font-medium min-w-[32px]">
                        {Math.round((modCompletedItems / moduleItems.length) * 100)}%
                      </span>
                    </div>
                  </div>
                  {/* Mobile-only progress bar */}
                  <div className="mt-3 flex items-center gap-3 sm:hidden">
                    <div className="h-1.5 flex-1 bg-muted rounded-full overflow-hidden">
                      <div 
                        className="h-full bg-primary rounded-full transition-all duration-500" 
                        style={{ width: `${(modCompletedItems / moduleItems.length) * 100}%` }} 
                      />
                    </div>
                    <span className="text-xs text-muted-foreground font-medium min-w-[32px]">
                      {Math.round((modCompletedItems / moduleItems.length) * 100)}%
                    </span>
                  </div>
                </div>
                <div className={`p-2 rounded-full transition-all duration-300 flex-shrink-0 ${isOpen ? 'bg-primary/10 text-primary rotate-180' : 'bg-muted text-muted-foreground'}`}>
                  <ChevronDown className="w-6 h-6" />
                </div>
              </button>
              
              {isOpen && (
                <div className="p-6 pt-0 border-t border-border/50">
                  <ul className="space-y-3 mt-6">
                    {moduleItems.map((item, itemIndex) => {
                      const globalIndex = mod.start + itemIndex;
                      const isChecked = checkedItems.has(globalIndex);
                      const hasContent = itemsWithContent.includes(globalIndex);
                      
                      return (
                        <li key={globalIndex} className={`flex items-center gap-4 p-3 rounded-xl transition-colors group ${hasContent ? 'bg-amber-500/10 border border-amber-500/20 hover:bg-amber-500/20' : 'hover:bg-muted/40'}`}>
                          <input 
                            type="checkbox" 
                            id={`check-${globalIndex}`}
                            checked={isChecked}
                            onChange={() => toggleCheck(globalIndex)}
                            className="w-5 h-5 rounded border-border text-emerald-600 focus:ring-emerald-600 flex-shrink-0 cursor-pointer transition-all"
                          />
                          <Link 
                            href={`${baseUrl}/${globalIndex}`}
                            className={`text-base leading-relaxed transition-colors flex-1 flex items-center justify-between ${isChecked ? 'text-emerald-800 dark:text-emerald-400 font-medium' : 'text-foreground group-hover:text-primary'}`}
                          >
                            <div>
                              <span className="font-semibold mr-2 opacity-70">{itemIndex + 1}.</span>
                              {item}
                            </div>
                            {hasContent && (
                              <div className="flex items-center gap-1.5 text-amber-600 dark:text-amber-400 text-xs font-semibold bg-amber-500/10 px-2.5 py-1 rounded-full ml-4 whitespace-nowrap border border-amber-500/20">
                                <FileText className="w-3.5 h-3.5" />
                                Read
                              </div>
                            )}
                          </Link>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
