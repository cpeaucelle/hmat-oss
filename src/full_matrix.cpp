/*
  HMat-OSS (HMatrix library, open source software)

  Copyright (C) 2014-2015 Airbus Group SAS

  This program is free software; you can redistribute it and/or
  modify it under the terms of the GNU General Public License
  as published by the Free Software Foundation; either version 2
  of the License, or (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program; if not, write to the Free Software
  Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

  http://github.com/jeromerobert/hmat-oss
*/

/*! \file
  \ingroup HMatrix
  \brief Dense Matrix implementation.
*/
#include "config.h"

#ifdef __INTEL_COMPILER
#include <mathimf.h>
#else
#include <cmath>
#endif

#include "full_matrix.hpp"

#include "data_types.hpp"
#include "lapack_overloads.hpp"
#include "blas_overloads.hpp"
#include "lapack_exception.hpp"
#include "common/memory_instrumentation.hpp"
#include "system_types.h"
#include "common/my_assert.h"
#include "common/context.hpp"

#include <cstring> // memset
#include <algorithm> // swap
#include <iostream>
#include <fstream>
#include <cmath>
#include <fcntl.h>
#include <complex>

#include <sys/stat.h>

#ifdef HAVE_UNISTD_H
#include <unistd.h>
#endif

#include <stdlib.h>
#include <chrono>

namespace hmat {


/** FullMatrix */

  template<typename T>
FullMatrix<T>::FullMatrix(T* _m, const IndexSet*  _rows, const IndexSet*  _cols, int _lda)
  : data(_m, _rows->size(), _cols->size(), _lda), triUpper_(false), triLower_(false),
    rows_(_rows), cols_(_cols), pivots(NULL), diagonal(NULL) {
  assert(rows_);
  assert(cols_);
  _compressor = nullptr;
}

template<typename T>
FullMatrix<T>::FullMatrix(ScalarArray<T> *s, const IndexSet*  _rows, const IndexSet*  _cols)
  : data(*s), triUpper_(false), triLower_(false),
    rows_(_rows), cols_(_cols), pivots(NULL), diagonal(NULL) {
  assert(rows_);
  assert(cols_);
  // check the coherency between IndexSet and ScalarArray
  assert(rows_->size() == s->rows);
  assert(cols_->size() == s->cols);
  _compressor = nullptr;
}

template<typename T>
FullMatrix<T>::FullMatrix(const IndexSet*  _rows, const IndexSet*  _cols, bool zeroinit)
  : data(_rows->size(), _cols->size(), zeroinit), triUpper_(false), triLower_(false),
    rows_(_rows), cols_(_cols), pivots(NULL), diagonal(NULL) {
  assert(rows_);
  assert(cols_);
  _compressor = nullptr;
}

template<typename T> FullMatrix<T>::~FullMatrix() {
  if (pivots) {
    free(pivots);
  }
  if (diagonal) {
    delete diagonal;
  }
  if (_compressor) {
    delete _compressor;
    _compressor = nullptr;
  }
}

template<typename T> void FullMatrix<T>::clear() {
  if(_compressor) {
    int n_cols = _compressor->n_cols;
    delete _compressor;
    _compressor = nullptr;
    data.resize(n_cols);
  }
  data.clear();
  if (diagonal)
    diagonal->clear();
}

template<typename T> size_t FullMatrix<T>::storedZeros() const {
  return data.storedZeros();
}

template<typename T> void FullMatrix<T>::scale(T alpha) {
  data.scale(alpha);
  if (diagonal)
    diagonal->scale(alpha);
}

template<typename T> void FullMatrix<T>::transpose() {
  assert(!isFPcompressed() && "ERROR : Trying to transpose a FPcompressed FullMatrix.");
  data.transpose();
  std::swap(rows_, cols_);
  // std::swap(triUpper_, triLower_) won't work because you can't swap bitfields
  if (triUpper_) {
    triUpper_ = false;
    triLower_ = true;
  } else if (triLower_) {
    triLower_ = false;
    triUpper_ = true;
  }
}

template<typename T> FullMatrix<T>* FullMatrix<T>::copy(FullMatrix<T>* result) const {
  assert(!isFPcompressed() && "ERROR : Trying to copy a compressed FullMatrix. Use HMatrix::copy() to ensure prior decompression.");

  if(this == result)
    return result;

  if(result == nullptr)
  {
    result = new FullMatrix<T>(rows_, cols_, false);
  }
  else
  {
    if (result->_compressor)
    {
      delete result->_compressor;
      result->_compressor = nullptr;
    }
    result->rows_ = rows_;
    result->cols_ = cols_;
  }

  data.copy(&result->data);

  if (diagonal) {
    if(!result->diagonal)
      result->diagonal = new Vector<T>(rows());
    diagonal->copy(result->diagonal);
  }
  else if (result->diagonal)
  {
    delete result->diagonal;
    result-> diagonal = nullptr;
  }

  if (pivots) {
    if (result->pivots)
      free(result->pivots);
    result->pivots = static_cast<int*>(malloc(static_cast<size_t>(rows()) * sizeof(int)));
    HMAT_ASSERT(result->pivots);
    memcpy(result->pivots, pivots, static_cast<size_t>(rows()) * sizeof(int));
  } else if (result->pivots) {
    free(result->pivots);
    result->pivots = nullptr;
  }

  result->triLower_ = triLower_;
  result->triUpper_ = triUpper_;
  return result;
}

template<typename T> FullMatrix<T>* FullMatrix<T>::copyAndTranspose() const {
  assert(!isFPcompressed() && "ERROR : Trying to copyAndTranspose a compressed FullMatrix. Use HMatrix::copy() to ensure prior decompression.");
  assert(cols_);
  assert(rows_);
  FullMatrix<T>* result = new FullMatrix<T>(cols_, rows_);
  data.copyAndTranspose(&result->data);
  return result;
}

template<typename T> const FullMatrix<T>* FullMatrix<T>::subset(const IndexSet* subRows,
                                                                const IndexSet* subCols) const {
  assert(subRows->isSubset(*rows_));
  assert(subCols->isSubset(*cols_));
  // The offset in the matrix, and not in all the indices
  int rowsOffset = subRows->offset() - rows_->offset();
  int colsOffset = subCols->offset() - cols_->offset();
  ScalarArray<T> sub(data, rowsOffset, subRows->size(), colsOffset, subCols->size());
  return new FullMatrix<T>(&sub, subRows, subCols);
}


template<typename T>
void FullMatrix<T>::gemm(char transA, char transB, T alpha,
                         const FullMatrix<T>* a, const FullMatrix<T>* b,
                         T beta) {
  data.gemm(transA, transB, alpha, &a->data, &b->data, beta);
}

template<typename T>
void FullMatrix<T>::multiplyWithDiagOrDiagInv(const Vector<T>* d, bool inverse, Side side) {
  data.multiplyWithDiagOrDiagInv(d, inverse, side);
}

template<typename T>
void FullMatrix<T>::ldltDecomposition() {
  // Void matrix
  if (rows() == 0 || cols() == 0) return;

  HMAT_ASSERT(rows() == cols());
  diagonal = new Vector<T>(rows());
  HMAT_ASSERT(diagonal);
  data.ldltDecomposition(*diagonal);

  triLower_ = true;
  assert(!isTriUpper());
}

template<typename T>
void FullMatrix<T>::lltDecomposition() {
  // Void matrix
  if (rows() == 0 || cols() == 0) return;

  data.lltDecomposition();

  triLower_ = true;
  assert(!isTriUpper());
}

template<typename T>
void FullMatrix<T>::luDecomposition() {
  // Void matrix
  if (rows() == 0 || cols() == 0) return;

  pivots = (int*) calloc(rows(), sizeof(int));
  HMAT_ASSERT(pivots);
  data.luDecomposition(pivots);
}

template<typename T>
FactorizationData<T> FullMatrix<T>::getFactorizationData(Factorization algo) const {
  FactorizationData<T> result = { algo, {} };
  if (algo == Factorization::LU) {
    HMAT_ASSERT(pivots);
    result.data.pivots = pivots;
  } else if (algo == Factorization::LDLT) {
    HMAT_ASSERT(diagonal);
    result.data.diagonal = diagonal;
  }
  return result;
}

template<typename T>
void FullMatrix<T>::solveLowerTriangularLeft(ScalarArray<T>* x, Factorization algo, Diag diag, Uplo uplo) const {
  // Void matrix
  if (x->rows == 0 || x->cols == 0) return;
  FactorizationData<T> context = getFactorizationData(algo);
  data.solveLowerTriangularLeft(x, context, diag, uplo);
}


// The resolution of the upper triangular system does not need to
//  change the order of columns.
//  The pivots are not necessary here, but this helps to check
//  the matrix was factorized before.

template<typename T>
void FullMatrix<T>::solveUpperTriangularRight(ScalarArray<T>* x, Factorization algo, Diag diag, Uplo uplo) const {
  // Void matrix
  if (x->rows == 0 || x->cols == 0) return;
  FactorizationData<T> context = getFactorizationData(algo);
  data.solveUpperTriangularRight(x, context, diag, uplo);
}

template<typename T>
void FullMatrix<T>::solveUpperTriangularLeft(ScalarArray<T>* x, Factorization algo, Diag diag, Uplo uplo) const {
  // Void matrix
  if (x->rows == 0 || x->cols == 0) return;
  FactorizationData<T> context = getFactorizationData(algo);
  data.solveUpperTriangularLeft(x, context, diag, uplo);
}

template<typename T>
void FullMatrix<T>::solve(ScalarArray<T>* x) const {
  // Void matrix
  if (x->rows == 0 || x->cols == 0) return;
  FactorizationData<T> context = getFactorizationData(Factorization::LU);
  data.solve(x, context);
}


template<typename T>
void FullMatrix<T>::inverse() {
  assert(rows() == cols());
  data.inverse();
}


template<typename T>
void FullMatrix<T>::copyMatrixAtOffset(const FullMatrix<T>* a,
                                       int rowOffset, int colOffset) {
  data.copyMatrixAtOffset(&a->data, rowOffset, colOffset);
}

template<typename T>
void FullMatrix<T>::axpy(T alpha, const FullMatrix<T>* a) {
  data.axpy(alpha, &a->data);
}

template<typename T>
double FullMatrix<T>::normSqr() const {
  return data.normSqr();
}

template<typename T> double FullMatrix<T>::norm() const {
  return data.norm();
}

template<typename T> void FullMatrix<T>::addRand(double epsilon) {
  DECLARE_CONTEXT;
  data.addRand(epsilon);
}

template<typename T> void FullMatrix<T>::fromFile(const char * filename) {
  data.fromFile(filename);
}

template<typename T> void FullMatrix<T>::toFile(const char *filename) const {
  data.toFile(filename);
}

template<typename T> size_t FullMatrix<T>::memorySize() const {
   return data.memorySize();
}

template<typename T> void FullMatrix<T>::checkNan() const {
  data.checkNan();
  if (diagonal)
    diagonal->checkNan();
}

template<typename T> bool FullMatrix<T>::isZero() const {
  bool res = data.isZero();
  if (diagonal)
    res = res & diagonal->isZero();
  return res;
}

template<typename T> void FullMatrix<T>::conjugate() {
  data.conjugate();
  if (diagonal)
    diagonal->conjugate();
}

template <typename T>
void FullMatrix<T>::FPcompress(double epsilon, hmat_FPcompress_t method)
{
  if(isFPcompressed()) //Already compressed !
  {
    return;
  }

  if(data.rows == 0 || data.cols == 0)
  {
    return;
  }
  assert(data.lda == data.rows && "ERROR : Trying to FPcompress a non-contiguous FullMatrix subset (lda != rows).");

  auto start = std::chrono::high_resolution_clock::now();
  
  size_t sizeD = static_cast<size_t>(data.rows) * static_cast<size_t>(data.cols);
  double normD = data.norm();

  // Factor 0.1 balances the relative forward error contribution of near-field/diagonal
  // dense blocks against far-field Rk blocks (empirically 6x-10x more sensitive with ZFP).
  double delta = (normD > 0.0) ? (0.1*epsilon * normD /sqrt(static_cast<double>(sizeD)) ) : 1.0;

  _compressor = new FPSimpleCompressor<T>(method);
  _compressor->n_rows = data.rows;
  _compressor->n_cols = data.cols;


  _compressor->compressor->compress(data.ptr(), sizeD, delta);
  double ratio = _compressor->compressor->get_ratio();

  if(ratio < 1.05)
  {
    delete _compressor;
    _compressor = nullptr;
    return;
  }

  _compressor->compressionRatio = ratio;
  data.freeMemory();

  auto end = std::chrono::high_resolution_clock::now();
  _compressor->compressionTime = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
}


template <typename T>
float FullMatrix<T>::FPdecompress()
{
  if(!isFPcompressed())
  {
    return 0;
  }
  if(!(_compressor->compressor))
  {
    delete _compressor;
    _compressor = nullptr;
    return 0;
  }

  auto start = std::chrono::high_resolution_clock::now();

  data.resize(_compressor->n_cols);
  _compressor->compressor->decompress(data.ptr());

  auto end = std::chrono::high_resolution_clock::now();

  delete _compressor;
  _compressor = nullptr;

 return std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
}

template <typename T>
FullMatrix<T> *FullMatrix<T>::FPdecompressCopy(FullMatrix<T> *result) const
{
  if(!isFPcompressed())
  {
    return copy(result);
  }

  assert(this != result && "ERROR : Use FPdecompress() instead of FPDecompressCopy() for in-place decompression.");

  if(result == nullptr)
  {
    result = new FullMatrix<T>(rows_, cols_, false);
  }
  else
  {
    if(result->_compressor)
    {
      delete result->_compressor;
      result->_compressor = nullptr;
    }
    result->rows_ = rows_;
    result->cols_ = cols_;
    assert(result->data.rows == _compressor->n_rows);
    if(result->data.cols != _compressor->n_cols || result->data.ptr() == nullptr)
    {
      result->data.resize(_compressor->n_cols);
    }
  }
  

  if (diagonal) {
    if(!result->diagonal)
      result->diagonal = new Vector<T>(_compressor->n_rows);
    diagonal->copy(result->diagonal);
  }
  else if (result->diagonal)
  {
    delete result->diagonal;
    result->diagonal = nullptr;
  }

  if (pivots)
  {
    if (result->pivots)
      free(result->pivots);
    result->pivots = static_cast<int*>(malloc(static_cast<size_t>(_compressor->n_rows) * sizeof(int)));
    HMAT_ASSERT(result->pivots);
    memcpy(result->pivots, pivots, static_cast<size_t>(_compressor->n_rows) * sizeof(int));
  }
  else if (result->pivots)
  {
    free(result->pivots);
    result->pivots = nullptr;
  }


  result->triLower_ = triLower_;
  result->triUpper_ = triUpper_;

  if(_compressor->compressor)
  {
    assert(result->data.lda == result->data.rows);
    auto start = std::chrono::high_resolution_clock::now();
    _compressor->compressor->decompressCopy(result->data.ptr());
    auto end = std::chrono::high_resolution_clock::now();
    _compressor->decompressionTime = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  }
 
  return result;
}


template<typename T> std::string FullMatrix<T>::description() const {
    std::ostringstream convert;
    convert << "FullMatrix " << this->rows_->description() << "x" << this->cols_->description() ;
    if (isFPcompressed()) {
      convert << " [FPcompressed, ratio=" << _compressor->compressionRatio << "]";
    } else {
      convert << " norm=" << norm();
    }
    return convert.str();
}

// the classes declaration
template class FullMatrix<S_t>;
template class FullMatrix<D_t>;
template class FullMatrix<C_t>;
template class FullMatrix<Z_t>;

}  // end namespace hmat
