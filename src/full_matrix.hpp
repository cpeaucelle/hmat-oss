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
  \brief Dense Matrix type used by the HMatrix library.
*/
#ifndef _FULL_MATRIX_HPP
#define _FULL_MATRIX_HPP
#include <cstddef>




#include "data_types.hpp"
#include "scalar_array.hpp"
#include "cluster_tree.hpp"


namespace hmat {

  template<typename T>
  class FPCompressorInterface    {
  public:
      virtual void compress(T* data, size_t size, double epsilon) = 0;
  
      virtual std::vector<T> decompress() = 0;

      virtual void decompress(T* dest) = 0;

      virtual std::vector<T> decompressCopy() = 0;

      virtual void decompressCopy(T* dest) = 0;
  
      virtual double get_ratio() = 0;
  
      virtual ~FPCompressorInterface() {};

      virtual FPCompressorInterface* copy() = 0;

      // Debug fonction that prints the relative frobenius norm between the original data and the decompressed data.
      // At the end of the execution, the block is compressed, thus this fonction can replace the compress() function 
      // for debug purposes without altering the behaviour of algorithms
      void debug_compare(T* data, size_t size, double epsilon) {
        // 1. Saving original data
        std::vector<T> original(data, data + size);

        // 2. Compression (In place)
        this->compress(data, size, epsilon);

        // 3. Decompression in a temporary vector
        // decompressCopy allows to keep the internal buffer of the compressed data intact, 
        // allowing the block to remain in a "compressed" state
        // in the case the programm keeps running afterwards
        std::vector<T> decompressed = this->decompressCopy();

        // 4. Computing norms
        double norm_diff_sq = 0.0;
        double norm_orig_sq = 0.0;
        double max_abs_err = 0.0;

        for (size_t i = 0; i < size; ++i) {
            // std::abs automatically handles reals (double) and complex (std::complex) types
            double diff = std::abs(original[i] - decompressed[i]);
            double val = std::abs(original[i]);

            norm_diff_sq += diff * diff;
            norm_orig_sq += val * val;

            if (diff > max_abs_err) {
                max_abs_err = diff;
            }
        }

        double rel_l2_error = (norm_orig_sq == 0.0) ? 0.0 : std::sqrt(norm_diff_sq / norm_orig_sq);
        
        // 5. Evaluate the contract (with a tiny margin for floating-point inaccuracies)
        bool is_contract_respected = (max_abs_err <= epsilon * 1.000001);
        const char* status = is_contract_respected ? "PASSED" : "FAILED";

        // 6. Print diagnostics using fprintf
        fprintf(stdout, "[Debug] Status: %-6s | Data size: %zu | Local Delta: %e | Max Abs Error: %e | Block Rel Error: %e | Ratio: %f\n", 
                status, size, epsilon, max_abs_err, rel_l2_error, this->get_ratio());
    }
  
  };


  template<typename T>
  FPCompressorInterface<T>* initCompressor(hmat_FPcompress_t method);
  
}


#include "h_matrix.hpp"

namespace hmat {



  template<typename T>
struct FPSimpleCompressor{
    int n_rows;
    int n_cols;
    FPCompressorInterface<T>* compressor;

    double compressionRatio;
    double compressionTime;
    double decompressionTime;

    FPSimpleCompressor(hmat_FPcompress_t method = hmat_FPcompress_t::DEFAULT_COMPRESSOR, int rows = 0, int cols = 0) : 
      n_rows(rows), n_cols(cols), compressor(initCompressor<T>(method)), compressionRatio(1.0), compressionTime(0.0), decompressionTime(0.0) {}

    ~FPSimpleCompressor()
    {
      delete compressor;
      compressor = nullptr;
    }

    FPSimpleCompressor(const FPSimpleCompressor&) = delete;
    FPSimpleCompressor& operator=(const FPSimpleCompressor&) = delete;

    FPSimpleCompressor* copy() const {
      return new FPSimpleCompressor(
        compressor ? compressor->copy() : nullptr,
        n_rows, n_cols, compressionRatio, compressionTime, decompressionTime);
    }

private:
    FPSimpleCompressor(FPCompressorInterface<T>* comp, int rows, int cols,
                       double ratio, double cTime, double dTime)
      : n_rows(rows),
        n_cols(cols),
        compressor(comp),
        compressionRatio(ratio),
        compressionTime(cTime),
        decompressionTime(dTime) {}
};

  /*! \brief Templated dense Matrix type.

  The template parameter represents the scalar type of the matrix elements.  The
  supported types are \a S_t, \a D_t, \a C_t and \a Z_t, as defined in
  @data_types.hpp.
 */
template<typename T> class FullMatrix {
public:
  ScalarArray<T> data;
private:
  /*! Is this matrix upper triangular? */
  unsigned char triUpper_:1;
  /*! Is this matrix lower triangular? */
  unsigned char triLower_:1;
  /// Disallow the copy
  FullMatrix(const FullMatrix<T>& o);

public:
  const IndexSet *rows_;
  const IndexSet *cols_;

  FPSimpleCompressor<T>* _compressor;

public:
  /*! Holds the pivots for the LU decomposition. */
  int* pivots;
  /*! Diagonal in an LDL^t factored matrix */
  Vector<T>* diagonal;

  /** \brief Initialize the matrix with existing data.

      In this case the matrix doesn't own the data (the memory is not
      freed at the object destruction).
       The represented matrix R corresponds to a set of indices _rows and _cols.

      \param _m Pointer to the data
      \param _rows indices of the rows
      \param _cols indices of the columns
      \param lda Leading dimension, as in BLAS
   */
  FullMatrix(T* _m, const IndexSet*  _rows, const IndexSet*  _cols, int _lda=-1);
  /** \brief Initialize the matrix with an existing ScalarArray and 2 IndexSets.

      In this case the matrix doesn't own the data (the memory is not
      freed at the object destruction).
      \param _s a ScalarArray
      \param _rows indices of the rows
      \param _cols indices of the columns
   */
  FullMatrix(ScalarArray<T> *s, const IndexSet*  _rows, const IndexSet*  _cols);
  /** \brief Create an empty matrix, filled with 0s.

     In this case, the memory is freed when the object is destroyed.

      \param _rows indices of the rows
      \param _cols indices of the columns
   */
  FullMatrix(const IndexSet*  _rows, const IndexSet*  _cols, bool zeroinit=true);
  ~FullMatrix();

  bool isTriUpper() const {
      return triUpper_;
  }

  bool isTriLower() const {
      return triLower_;
  }

  int rows() const {
    int r = _compressor ? _compressor->n_rows : data.rows;
    assert(r==this->rows_->size());
    return r;
  }
  int cols() const {
    int c = _compressor ? _compressor->n_cols : data.cols;
    assert(c==this->cols_->size());
    return c;
  }

  /** This <- 0.
   */
  void clear();
  /** \brief Returns number of allocated zeros
   */
  size_t storedZeros() const;
  /** \brief this *= alpha.

      \param alpha The scaling factor.
   */
  void scale(T alpha);
  /** \brief Transpose in place.
   */
  void transpose();
  /** Return a copy of this.
   */
  FullMatrix<T>* copy(FullMatrix<T>* result = NULL) const;
  /** \brief Return a new matrix that is a transposed version of this.
   */
  FullMatrix<T>* copyAndTranspose() const;

  /**  Returns a pointer to a new FullMatrix representing a subset of indices.
       The pointer is supposed to be read-only (for efficiency reasons).

       \param subRows subset of rows
       \param subCols subset of columns
       \return pointer to a new matrix with subRows and subCols.
   */
  const FullMatrix<T>* subset(const IndexSet* subRows, const IndexSet* subCols) const ;

  /** this = alpha * op(A) * op(B) + beta * this

      Standard "GEMM" call, as in BLAS.

      \param transA 'N' or 'T', as in BLAS
      \param transB 'N' or 'T', as in BLAS
      \param alpha alpha
      \param a the matrix A
      \param b the matrix B
      \param beta beta
   */
  void gemm(char transA, char transB, T alpha, const FullMatrix<T>* a,
            const FullMatrix<T>* b, T beta);
  /*! \brief B <- B*D or B <- B*D^-1  (or with D on the left).

    B = this, and D a diagonal matrix.

     \param d  D
     \param inverse true : B<-B*D^-1, false B<-B*D
     \param left true : B<-D*B, false B<-B*D
  */
  void multiplyWithDiagOrDiagInv(const Vector<T>* d, bool inverse, Side side = Side::RIGHT);
  /*! \brief Compute a LU factorization in place.
   */
  void luDecomposition();
  /*! \brief Compute a LDLt factorization in place.
   */
  void ldltDecomposition();
  /*! \brief Compute a LLt factorization in place (aka Cholesky).
   */
  void lltDecomposition();
  /*! \brief Helper function */
  FactorizationData<T> getFactorizationData(Factorization algo) const;
  /*! \brief Solve the system L X = B, with B = X on entry, and L = this.

    This function requires the matrix to be factored by
    HMatrix::luDecomposition() beforehand.

    \param x B on entry, the solution on exit.
   */
  void solveLowerTriangularLeft(ScalarArray<T>* x, Factorization algo, Diag diag, Uplo uplo) const;
  /*! \brief Solve the system X U = B, with B = X on entry, and U = this.

    This function requires the matrix to be factored by
    HMatrix::luDecomposition() beforehand.

    \param x B on entry, the solution on exit.
   */
  void solveUpperTriangularRight(ScalarArray<T>* x, Factorization algo, Diag diag, Uplo uplo) const;
  /*! \brief Solve the system U X = B, with B = X on entry, and U = this.

    This function requires the matrix to be factored by
    HMatrix::luDecomposition() beforehand.

    \param x B on entry, the solution on exit.
   */
  void solveUpperTriangularLeft(ScalarArray<T>* x, Factorization algo, Diag diag, Uplo uplo) const;
  /*! \brief Solve the system U X = B, with B = X on entry, and U = this.

    This function requires the matrix to be factored by
    HMatrix::luDecomposition() beforehand.

    \param x B on entry, the solution on exit.
   */
  void solve(ScalarArray<T>* x) const;
  /*! \brief Compute the inverse of this in place.
   */
  void inverse();
  /*! Copy a matrix A into 'this' at offset (rowOffset, colOffset) (indices start at 0).

    \param a the matrix A
    \param rowOffset the row offset
    \param colOffset the column offset
   */
  void copyMatrixAtOffset(const FullMatrix<T>* a, int rowOffset, int colOffset);
  /*! \brief this += alpha * A

    \param a the Matrix A
   */
  void axpy(T alpha, const FullMatrix<T>* a);
  /*! \brief Return square of the Frobenius norm of the matrix.

    \return the matrix norm.
   */
  double normSqr() const;
  /*! \brief Return the Frobenius norm of the matrix.

    \return the matrix norm.
   */
  double norm() const;
   /*! \brief  Add an alea, term by term, to the matrix.
   */
  void addRand(double epsilon);
  /*! \brief Write the matrix to a binary file.

    \param filename output filename
   */
  void toFile(const char *filename) const;

  void fromFile(const char * filename);
  /** Simpler accessors for the data.

      There are 2 types to allow matrix modification or not.
   */
  inline T& get(int i, int j) {
    return data.get(i,j);
  }
  inline T get(int i, int j) const {
    return data.get(i,j);
  }
  /*! Check the matrix for the presence of NaN numbers.

    If a NaN is found, an assertion is triggered.
   */
  void checkNan() const;

  /*! Returns true if the matrix contains only zero values.
   */
  bool isZero() const ;

  /*! Conjugate the content of the complex matrix */
  void conjugate();

  /** Compress a full block using FP compresison */
  void FPcompress(double epsilon, hmat_FPcompress_t method = hmat_FPcompress_t::DEFAULT_COMPRESSOR);

  /**Decompress the full block after FP compression. Return the decompression time */
  float FPdecompress();

  /** Decompress the full block after FP compression into a copy of the original full block */
  FullMatrix<T>* FPdecompressCopy(FullMatrix<T>* result = NULL) const;

  /** Return True iff the full matrix is FP compressed */
  bool isFPcompressed() const {
    return _compressor != nullptr;
}

  size_t memorySize() const; //TODO not used

  /*! \brief Return a short string describing the content of this FullMatrix for debug (like: "FullMatrix [320, 452]x[760, 890] norm=22.34758")
    */
  std::string description() const;
};


} // end namespace hmat

#endif
